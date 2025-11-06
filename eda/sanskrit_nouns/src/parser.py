import csv
import unicodedata as U
from typing import Dict, Callable, Optional

# Each lambda function takes an inflected string and applies the
# specific reverse sandhi/morphological rule for that exact slot
# to recover the lemma (stem).

_DUAL_YOH_ALIASES = ('योः', 'योस्', 'यो:') # Different corpora have different conventions

def nfc(x): return U.normalize('NFC', x)

VISARGA = ('ः', 'स्', ':')  # common in OCR/ASCII-ized corpora

OH   = tuple('ो' + v for v in VISARGA)     # oḥ ~ ोः/ोस्/ो:
UH   = tuple('ु' + v for v in VISARGA)     # uḥ ~ ुः/ुस्/ु:
UHH  = tuple('ू' + v for v in VISARGA)     # ūḥ ~ ूः/ूस्/ू:
VAH  = tuple(('व' + v) for v in VISARGA)   # vaḥ ~ वः/वस्/व:
VOH  = tuple(('्वो' + v) for v in VISARGA) # voḥ ~ ्वोः/्वोस्/्वो:
BHIH = ('भिः', 'भिस्')                    # bhiḥ ~ भिः/भिस्
BHYAH= ('भ्यः', 'भ्यस्')                   # bhyaḥ ~ भ्यः/भ्यस्

def remove_any_suffix(s, endings):
    s = nfc(s)
    # longest-first so 'वः' beats 'ः', '्वोः' beats 'ोः', etc.
    for suf in sorted(endings, key=len, reverse=True):
        if s.endswith(suf):
            return s[: -len(suf)], True
    return s, False

REVERSE_RULES: Dict[str, Dict[str, Callable[[str], str]]] = {
    "a-stem-masc": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),  # देवः -> देव
        "NOM;DU":   lambda s: s.removesuffix('ौ'),  # देवौ -> देव
        "NOM;PL":   lambda s: s.removesuffix('ाः'), # देवाः -> देव
        "VOC;SG":   lambda s: s,                   # देव -> देव
        "VOC;DU":   lambda s: s.removesuffix('ौ'),  # देवौ -> देव
        "VOC;PL":   lambda s: s.removesuffix('ाः'), # देवाः -> देव
        "ACC;SG":   lambda s: s.removesuffix('म्'),  # देवम् -> देव
        "ACC;DU":   lambda s: s.removesuffix('ौ'),  # देवौ -> देव
        "ACC;PL":   lambda s: s.removesuffix('ान्'), # देवान् -> देव
        "INS;SG":   lambda s: s.removesuffix('ेन'), # देवेन -> देव
        "INS;DU":   lambda s: s.removesuffix('ाभ्याम्'), # देवाभ्याम् -> देव
        "INS;PL":   lambda s: s.removesuffix('ैः'), # देवैः -> देव
        "DAT;SG":   lambda s: s.removesuffix('ाय'), # देवाय -> देव
        "DAT;DU":   lambda s: s.removesuffix('ाभ्याम्'), # देवाभ्याम् -> देव
        "DAT;PL":   lambda s: s.removesuffix('ेभ्यः'), # देवेभ्यः -> देव
        "ABL;SG":   lambda s: s.removesuffix('ात्'), # देवात् -> देव
        "ABL;DU":   lambda s: s.removesuffix('ाभ्याम्'), # देवाभ्याम् -> देव
        "ABL;PL":   lambda s: s.removesuffix('ेभ्यः'), # देवेभ्यः -> देव
        "GEN;SG":   lambda s: s.removesuffix('स्य'), # देवस्य -> देव
        "GEN;DU":   lambda s: s.removesuffix('योः'), # देवयोः -> देव
        "GEN;PL":   lambda s: s.removesuffix('ानाम्'), # देवानाम् -> देव
        "LOC;SG":   lambda s: s.removesuffix('े'),  # देवे -> देव
        "LOC;DU":   lambda s: s.removesuffix('योः'), # देवयोः -> देव
        "LOC;PL":   lambda s: s.removesuffix('ेषु'), # देवेषु -> देव
    },
    "a-stem-neut": {
        "NOM;SG":   lambda s: s.removesuffix('म्'),  # वनम् -> वन
        "NOM;DU":   lambda s: s.removesuffix('े'),  # वने -> वन
        "NOM;PL":   lambda s: s.removesuffix('ानि'), # वनानि -> वन
        "VOC;SG":   lambda s: s,                   # वन -> वन
        "VOC;DU":   lambda s: s.removesuffix('े'),  # वने -> वन
        "VOC;PL":   lambda s: s.removesuffix('ानि'), # वनानि -> वन
        "ACC;SG":   lambda s: s.removesuffix('म्'),  # वनम् -> वन
        "ACC;DU":   lambda s: s.removesuffix('े'),  # वने -> वन
        "ACC;PL":   lambda s: s.removesuffix('ानि'), # वनानि -> वन
        "INS;SG":   lambda s: s.removesuffix('ेन'), # वनेन -> वन
        "INS;DU":   lambda s: s.removesuffix('ाभ्याम्'), # वनाभ्याम् -> वन
        "INS;PL":   lambda s: s.removesuffix('ैः'), # वनैः -> वन
        "DAT;SG":   lambda s: s.removesuffix('ाय'), # वनाय -> वन
        "DAT;DU":   lambda s: s.removesuffix('ाभ्याम्'), # वनाभ्याम् -> वन
        "DAT;PL":   lambda s: s.removesuffix('ेभ्यः'), # वनेभ्यः -> वन
        "ABL;SG":   lambda s: s.removesuffix('ात्'), # वनात् -> वन
        "ABL;DU":   lambda s: s.removesuffix('ाभ्याम्'), # वनाभ्याम् -> वन
        "ABL;PL":   lambda s: s.removesuffix('ेभ्यः'), # वनेभ्यः -> वन
        "GEN;SG":   lambda s: s.removesuffix('स्य'), # वनस्य -> वन
        "GEN;DU":   lambda s: s.removesuffix('योः'), # वनयोः -> वन
        "GEN;PL":   lambda s: s.removesuffix('ानाम्'), # वनानाम् -> वन
        "LOC;SG":   lambda s: s.removesuffix('े'),  # वने -> वन
        "LOC;DU":   lambda s: s.removesuffix('योः'), # वनयोः -> वन
        "LOC;PL":   lambda s: s.removesuffix('ेषु'), # वनेषु -> वन
    },
    "ā-stem-fem": {
        "NOM;SG":   lambda s: s,                         # सेना -> सेना
        "NOM;DU":   lambda s: s.removesuffix('े') + 'ा',  # सेने -> सेना
        "NOM;PL":   lambda s: s.removesuffix('ाः') + 'ा', # सेनाः -> सेना
        "VOC;SG":   lambda s: s.removesuffix('े') + 'ा',  # सेने -> सेना
        "VOC;DU":   lambda s: s.removesuffix('े') + 'ा',  # सेने -> सेना
        "VOC;PL":   lambda s: s.removesuffix('ाः') + 'ा', # सेनाः -> सेना
        "ACC;SG":   lambda s: s.removesuffix('म्'),  # सेनाम् -> सेना
        "ACC;DU":   lambda s: s.removesuffix('े') + 'ा',  # सेने -> सेना
        "ACC;PL":   lambda s: s.removesuffix('ाः') + 'ा', # सेनाः -> सेना
        "INS;SG":   lambda s: s.removesuffix('या') + 'ा',  # सेनया -> सेना
        "INS;DU":   lambda s: s.removesuffix('ाभ्याम्') + 'ा', # सेनाभ्याम् -> सेना
        "INS;PL":   lambda s: s.removesuffix('ाभिः') + 'ा', # सेनाभिः -> सेना
        "DAT;SG":   lambda s: s.removesuffix('ायै') + 'ा',  # सेनायै -> सेना
        "DAT;DU":   lambda s: s.removesuffix('ाभ्याम्') + 'ा', # सेनाभ्याम् -> सेना
        "DAT;PL":   lambda s: s.removesuffix('ाभ्यः') + 'ा', # सेनाभ्यः -> सेना
        "ABL;SG":   lambda s: s.removesuffix('ायाः') + 'ा', # सेनायाः -> सेना
        "ABL;DU":   lambda s: s.removesuffix('ाभ्याम्') + 'ा', # सेनाभ्याम् -> सेना
        "ABL;PL":   lambda s: s.removesuffix('ाभ्यः') + 'ा', # सेनाभ्यः -> सेना
        "GEN;SG":   lambda s: s.removesuffix('ायाः') + 'ा', # सेनायाः -> सेना
        "GEN;DU": lambda s: next((s.removesuffix(suf) + 'ा'
                          for suf in _DUAL_YOH_ALIASES if s.endswith(suf)), s),  # सेनयोः -> सेना
        "GEN;PL":   lambda s: s.removesuffix('ानाम्') + 'ा', # सेनानाम् -> सेना
        "LOC;SG":   lambda s: s.removesuffix('ायाम्') + 'ा', # सेनायाम् -> सेना
        "LOC;DU": lambda s: next((s.removesuffix(suf) + 'ा'
                          for suf in _DUAL_YOH_ALIASES if s.endswith(suf)), s),  # सेनयोः -> सेना
        "LOC;PL":   lambda s: s.removesuffix('ासु') + 'ा',  # सेनासु -> सेना
    },
    "ī-stem-fem-reg": {
        "NOM;SG":   lambda s: s,                          # नदी -> नदी
        "NOM;DU":   lambda s: s.replace('द्यौ', 'दी'),    # नद्यौ -> नदी
        "NOM;PL":   lambda s: s.replace('द्यः', 'दी'),    # नद्यः -> नदी
        "VOC;SG":   lambda s: s.replace('दि', 'दी'),     # नदि -> नदी
        "VOC;DU":   lambda s: s.replace('द्यौ', 'दी'),    # नद्यौ -> नदी
        "VOC;PL":   lambda s: s.replace('द्यः', 'दी'),    # नद्यः -> नदी
        "ACC;SG":   lambda s: s.removesuffix('म्'),     # नदीम् -> नदी
        "ACC;DU":   lambda s: s.replace('द्यौ', 'दी'),    # नद्यौ -> नदी
        "ACC;PL":   lambda s: s.removesuffix('ः'),      # नदीः -> नदी
        "INS;SG":   lambda s: s.replace('द्या', 'दी'),    # नद्या -> नदी
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'),  # नदीभ्याम् -> नदी
        "INS;PL":   lambda s: s.removesuffix('भिः'),   # नदीभिः -> नदी
        "DAT;SG":   lambda s: s.replace('द्यै', 'दी'),    # नद्यै -> नदी
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'),  # नदीभ्याम् -> नदी
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'),   # नदीभ्यः -> नदी
        "ABL;SG":   lambda s: s.replace('द्याः', 'दी'),   # नद्याः -> नदी
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'),  # नदीभ्याम् -> नदी
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'),   # नदीभ्यः -> नदी
        "GEN;SG":   lambda s: s.replace('द्याः', 'दी'),   # नद्याः -> नदी
        "GEN;DU":   lambda s: s.replace('द्योः', 'दी'),   # नद्योः -> नदी
        "GEN;PL":   lambda s: s.removesuffix('नाम्'),   # नदीनाम् -> नदी
        "LOC;SG":   lambda s: s.replace('द्याम्', 'दी'),   # नद्याम् -> नदी
        "LOC;DU":   lambda s: s.replace('द्योः', 'दी'),   # नद्योः -> नदी
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # नदीषु -> नदी
    },
    "ī-stem-fem-root": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),     # धीः -> धी
        "NOM;DU":   lambda s: s.replace('ियौ', 'ी'),   # धियौ -> धी
        "NOM;PL":   lambda s: s.replace('ियः', 'ी'),   # धियः -> धी
        "VOC;SG":   lambda s: s.removesuffix('ः'),     # धीः -> धी
        "VOC;DU":   lambda s: s.replace('ियौ', 'ी'),   # धियौ -> धी
        "VOC;PL":   lambda s: s.replace('ियः', 'ी'),   # धियः -> धी
        "ACC;SG":   lambda s: s.replace('ियम्', 'ी'),   # धियम् -> धी
        "ACC;DU":   lambda s: s.replace('ियौ', 'ी'),   # धियौ -> धी
        "ACC;PL":   lambda s: s.replace('ियः', 'ी'),   # धियः -> धी
        "INS;SG":   lambda s: s.replace('िया', 'ी'),   # धिया -> धी
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # धीभ्याम् -> धी
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # धीभिः -> धी
        "DAT;SG":   lambda s: s.replace('िये', 'ी'),   # धिये -> धी
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # धीभ्याम् -> धी
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'),  # धीभ्यः -> धी
        "ABL;SG":   lambda s: s.replace('ियः', 'ी'),   # धियः -> धी
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # धीभ्याम् -> धी
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'),  # धीभ्यः -> धी
        "GEN;SG":   lambda s: s.replace('ियः', 'ी'),   # धियः -> धी
        "GEN;DU":   lambda s: s.replace('ियोः', 'ी'),  # धियोः -> धी
        "GEN;PL":   lambda s: s.replace('ियाम्', 'ी'),  # धियाम् -> धी
        "LOC;SG":   lambda s: s.replace('ियि', 'ी'),   # धियि -> धी
        "LOC;DU":   lambda s: s.replace('ियोः', 'ी'),  # धियोः -> धी
        "LOC;PL":   lambda s: s.removesuffix('षु'),   # धीषु -> धी
    },
    "ū-stem-fem": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),      # चमूः -> चमू
        "NOM;DU":   lambda s: s.replace('म्वौ', 'मू'),    # चम्वौ -> चमू
        "NOM;PL":   lambda s: s.replace('म्वः', 'मू'),    # चम्वः -> चमू
        "VOC;SG":   lambda s: s.replace('मु', 'मू'),     # चमु -> चमू
        "VOC;DU":   lambda s: s.replace('म्वौ', 'मू'),    # चम्वौ -> चमू
        "VOC;PL":   lambda s: s.replace('म्वः', 'मू'),    # चम्वः -> चमू
        "ACC;SG":   lambda s: s.removesuffix('म्'),      # चमूम् -> चमू
        "ACC;DU":   lambda s: s.replace('म्वौ', 'मू'),    # चम्वौ -> चमू
        "ACC;PL":   lambda s: s.removesuffix('ः'),      # चमूः -> चमू
        "INS;SG":   lambda s: s.replace('म्वा', 'मू'),    # चम्वा -> चमू
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'),  # चमूभ्याम् -> चमू
        "INS;PL":   lambda s: s.removesuffix('भिः'),   # चमूभिः -> चमू
        "DAT;SG":   lambda s: s.replace('म्वै', 'मू'),    # चम्वै -> चमू
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'),  # चमूभ्याम् -> चमू
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'),   # चमूभ्यः -> चमू
        "ABL;SG":   lambda s: s.replace('म्वाः', 'मू'),   # चम्वाः -> चमू
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'),  # चमूभ्याम् -> चमू
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'),   # चमूभ्यः -> चमू
        "GEN;SG":   lambda s: s.replace('म्वाः', 'मू'),   # चम्वाः -> चमू
        "GEN;DU":   lambda s: s.replace('म्वोः', 'मू'),   # चम्वोः -> चमू
        "GEN;PL":   lambda s: s.removesuffix('नाम्'),   # चमूनाम् -> चमू
        "LOC;SG":   lambda s: s.replace('म्वाम्', 'मू'),   # चम्वाम् -> चमू
        "LOC;DU":   lambda s: s.replace('म्वोः', 'मू'),   # चम्वोः -> चमू
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # चमूषु -> चमू
    },
    "i-stem-masc": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),    # अग्निः -> अग्नि
        "NOM;DU":   lambda s: s.removesuffix('ी') + 'ि', # अग्नी -> अग्नि
        "NOM;PL":   lambda s: s.removesuffix('यः') + 'ि', # अग्नयः -> अग्नि
        "VOC;SG":   lambda s: s.removesuffix('े') + 'ि',  # अग्ने -> अग्नि
        "VOC;DU":   lambda s: s.removesuffix('ी') + 'ि', # अग्नी -> अग्नि
        "VOC;PL":   lambda s: s.removesuffix('यः') + 'ि', # अग्नयः -> अग्नि
        "ACC;SG":   lambda s: s.removesuffix('म्'),    # अग्निम् -> अग्नि
        "ACC;DU":   lambda s: s.removesuffix('ी') + 'ि', # अग्नी -> अग्नि
        "ACC;PL":   lambda s: s.removesuffix('ीन्') + 'ि', # अग्नीन् -> अग्नि
        "INS;SG":   lambda s: s.removesuffix('ना') if s.endswith('ना') else s.removesuffix('णा'), # अग्निना -> अग्नि, रयिणा -> रयि
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # अग्निभ्याम् -> अग्नि
        "INS;PL":   lambda s: s.removesuffix('भिः'), # अग्निभिः -> अग्नि
        "DAT;SG":   lambda s: s.removesuffix('ये') + 'ि',  # अग्नये -> अग्नि
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # अग्निभ्याम् -> अग्नि
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # अग्निभ्यः -> अग्नि
        "ABL;SG":   lambda s: s.removesuffix('ेः') + 'ि',  # अग्नेः -> अग्नि
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # अग्निभ्याम् -> अग्नि
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # अग्निभ्यः -> अग्नि
        "GEN;SG":   lambda s: s.removesuffix('ेः') + 'ि',  # अग्नेः -> अग्नि
        "GEN;DU":   lambda s: s.removesuffix('्योः') + 'ि', # अग्न्योः -> अग्नि
        "GEN;PL":   lambda s: s.removesuffix('ीनाम्') + 'ि' if s.endswith('ीनाम्') else s.removesuffix('ीणाम्') + 'ि', # अग्नीनाम् -> अग्नि, रयीणाम् -> रयि
        "LOC;SG":   lambda s: s.removesuffix('ौ') + 'ि',  # अग्नौ -> अग्नि
        "LOC;DU":   lambda s: s.removesuffix('्योः') + 'ि', # अग्न्योः -> अग्नि
        "LOC;PL":   lambda s: s.removesuffix('षु'),  # अग्निषु -> अग्नि
    },
    "i-stem-neut": {
        "NOM;SG":   lambda s: s,                         # वारि -> वारि
        "NOM;DU":   lambda s: s.removesuffix('णी') + 'ि',  # वारिणी -> वारि
        "NOM;PL":   lambda s: s.removesuffix('ीणि') + 'ि', # वारीणि -> वारि
        "VOC;SG":   lambda s: s,                         # वारि -> वारि
        "VOC;DU":   lambda s: s.removesuffix('णी') + 'ि',  # वारिणी -> वारि
        "VOC;PL":   lambda s: s.removesuffix('ीणि') + 'ि', # वारीणि -> वारि
        "ACC;SG":   lambda s: s,                         # वारि -> वारि
        "ACC;DU":   lambda s: s.removesuffix('णी') + 'ि',  # वारिणी -> वारि
        "ACC;PL":   lambda s: s.removesuffix('ीणि') + 'ि', # वारीणि -> वारि
        "INS;SG":   lambda s: s.removesuffix('णा'),  # वारिणा -> वारि
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # वारिभ्याम् -> वारि
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # वारिभिः -> वारि
        "DAT;SG":   lambda s: s.removesuffix('णे'),  # वारिणे -> वारि
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # वारिभ्याम् -> वारि
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # वारिभ्यः -> वारि
        "ABL;SG":   lambda s: s.removesuffix('णः'),  # वारिणः -> वारि
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # वारिभ्याम् -> वारि
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # वारिभ्यः -> वारि
        "GEN;SG":   lambda s: s.removesuffix('णः'),  # वारिणः -> वारि
        "GEN;DU":   lambda s: s.removesuffix('णोः'),  # वारिणोः -> वारि
        "GEN;PL":   lambda s: s.removesuffix('ीणाम्') + 'ि', # वारीणाम् -> वारि
        "LOC;SG":   lambda s: s.removesuffix('णि'),  # वारिणि -> वारि
        "LOC;DU":   lambda s: s.removesuffix('णोः'),  # वारिणोः -> वारि
        "LOC;PL":   lambda s: s.removesuffix('षु'),   # वारिषु -> वारि
    },
    "i-stem-fem": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),    # मतिः -> मति
        "NOM;DU":   lambda s: s.removesuffix('ी') + 'ि', # मती -> मति
        "NOM;PL":   lambda s: s.removesuffix('यः') + 'ि', # मतयः -> मति
        "VOC;SG":   lambda s: s.removesuffix('े') + 'ि',  # मते -> मति
        "VOC;DU":   lambda s: s.removesuffix('ी') + 'ि', # मती -> मति
        "VOC;PL":   lambda s: s.removesuffix('यः') + 'ि', # मतयः -> मति
        "ACC;SG":   lambda s: s.removesuffix('म्'),    # मतिम् -> मति
        "ACC;DU":   lambda s: s.removesuffix('ी') + 'ि', # मती -> मति
        "ACC;PL":   lambda s: s.removesuffix('ीः') + 'ि', # मतीः -> मति
        "INS;SG":   lambda s: s.removesuffix('्या') + 'ि',  # मत्या -> मति
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # मतिभ्याम् -> मति
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # मतिभिः -> मति
        "DAT;SG":   lambda s: s.removesuffix('ये') + 'ि',  # मतये -> मति
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # मतिभ्याम् -> मति
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # मतिभ्यः -> मति
        "ABL;SG":   lambda s: s.removesuffix('ेः') + 'ि',  # मतेः -> मति
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # मतिभ्याम् -> मति
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # मतिभ्यः -> मति
        "GEN;SG":   lambda s: s.removesuffix('ेः') + 'ि',  # मतेः -> मति
        "GEN;DU":   lambda s: s.removesuffix('्योः') + 'ि', # मत्योः -> मति
        "GEN;PL":   lambda s: s.removesuffix('ीनाम्') + 'ि', # मतीनाम् -> मति
        "LOC;SG":   lambda s: s.removesuffix('ौ') + 'ि',  # मतौ -> मति
        "LOC;DU":   lambda s: s.removesuffix('्योः') + 'ि', # मत्योः -> मति
        "LOC;PL":   lambda s: s.removesuffix('षु'),   # मतिषु -> मति
    },
    "u-stem-masc": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),    # धनुः -> धनु
        "NOM;DU":   lambda s: s.removesuffix('ू') + 'ु', # धनू -> धनु
        "NOM;PL":   lambda s: s.removesuffix('वः') + 'ु', # धनवः -> धनु
        "VOC;SG":   lambda s: s.removesuffix('ो') + 'ु',  # धनो -> धनु
        "VOC;DU":   lambda s: s.removesuffix('ू') + 'ु', # धनू -> धनु
        "VOC;PL":   lambda s: s.removesuffix('वः') + 'ु', # धनवः -> धनु
        "ACC;SG":   lambda s: s.removesuffix('म्'),    # धनुम् -> धनु
        "ACC;DU":   lambda s: s.removesuffix('ू') + 'ु', # धनू -> धनु
        "ACC;PL":   lambda s: s.removesuffix('ून्') + 'ु', # धनून् -> धनु
        "INS;SG":   lambda s: s.removesuffix('ना'), # धनुना -> धनु
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # धनुभ्याम् -> धनु
        "INS;PL":   lambda s: s.removesuffix('भिः'), # धनुभिः -> धनु
        "DAT;SG":   lambda s: s.removesuffix('वे') + 'ु',  # धनवे -> धनु
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # धनुभ्याम् -> धनु
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # धनुभ्यः -> धनु
        "ABL;SG":   lambda s: s.removesuffix('ोः') + 'ु',  # धनोः -> धनु
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # धनुभ्याम् -> धनु
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # धनुभ्यः -> धनु
        "GEN;SG":   lambda s: s.removesuffix('ोः') + 'ु',  # धनोः -> धनु
        "GEN;DU":   lambda s: s.removesuffix('्वोः') + 'ु', # धन्वोः -> धनु
        "GEN;PL":   lambda s: s.removesuffix('ूनाम्') + 'ु', # धनूनाम् -> धनु
        "LOC;SG":   lambda s: s.removesuffix('ौ') + 'ु',  # धनौ -> धनु
        "LOC;DU":   lambda s: s.removesuffix('्वोः') + 'ु', # धन्वोः -> धनु
        "LOC;PL":   lambda s: s.removesuffix('षु'),   # धनुषु -> धनु
    },
    "u-stem-neut": {
        "NOM;SG":   lambda s: s,                         # अश्रु -> अश्रु
        "NOM;DU":   lambda s: s.removesuffix('णी') + 'ु',  # अश्रुणी -> अश्रु
        "NOM;PL":   lambda s: s.removesuffix('ूणि') + 'ु', # अश्रूणि -> अश्रु
        "VOC;SG":   lambda s: s,                         # अश्रु -> अश्रु
        "VOC;DU":   lambda s: s.removesuffix('णी') + 'ु',  # अश्रुणी -> अश्रु
        "VOC;PL":   lambda s: s.removesuffix('ूणि') + 'ु', # अश्रूणि -> अश्रु
        "ACC;SG":   lambda s: s,                         # अश्रु -> अश्रु
        "ACC;DU":   lambda s: s.removesuffix('णी') + 'ु',  # अश्रुणी -> अश्रु
        "ACC;PL":   lambda s: s.removesuffix('ूणि') + 'ु', # अश्रूणि -> अश्रु
        "INS;SG":   lambda s: s.removesuffix('णा'),  # अश्रुणा -> अश्रु
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # अश्रुभ्याम् -> अश्रु
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # अश्रुभिः -> अश्रु
        "DAT;SG":   lambda s: s.removesuffix('णे'),  # अश्रुणे -> अश्रु
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # अश्रुभ्याम् -> अश्रु
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # अश्रुभ्यः -> अश्रु
        "ABL;SG":   lambda s: s.removesuffix('णः'),  # अश्रुणः -> अश्रु
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # अश्रुभ्याम् -> अश्रु
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # अश्रुभ्यः -> अश्रु
        "GEN;SG":   lambda s: s.removesuffix('णः'),  # अश्रुणः -> अश्रु
        "GEN;DU":   lambda s: s.removesuffix('णोः'),  # अश्रुणोः -> अश्रु
        "GEN;PL":   lambda s: s.removesuffix('ूणाम्') + 'ु', # अश्रूणाम् -> अश्रु
        "LOC;SG":   lambda s: s.removesuffix('णि'),  # अश्रुणि -> अश्रु
        "LOC;DU":   lambda s: s.removesuffix('णोः'),  # अश्रुणोः -> अश्रु
        "LOC;PL":   lambda s: s.removesuffix('षु'),   # अश्रुषु -> अश्रु
    },
    "u-stem-fem": {
        "NOM;SG": lambda s: remove_any_suffix(s, UH)[0],                  # धेनुस्/धेनुः → धेनु
        "NOM;DU": lambda s: (remove_any_suffix(s, ('ू',))[0] + 'ु'),      # धेनू → धेनु
        "NOM;PL": lambda s: (remove_any_suffix(s, VAH)[0] + 'ु'),         # धेनवस्/वः → धेनु

        "VOC;SG": lambda s: (remove_any_suffix(s, ('ो',))[0] + 'ु'),      # धेनो → धेनु
        "VOC;DU": lambda s: (remove_any_suffix(s, ('ू',))[0] + 'ु'),      # धेनू → धेनु
        "VOC;PL": lambda s: (remove_any_suffix(s, VAH)[0] + 'ु'),         # धेनवस्/वः → धेनु

        "ACC;SG": lambda s: remove_any_suffix(s, ('म्',))[0],             # धेनुम् → धेनु
        "ACC;DU": lambda s: (remove_any_suffix(s, ('ू',))[0] + 'ु'),      # धेनू → धेनु
        "ACC;PL": lambda s: (remove_any_suffix(s, UHH)[0] + 'ु'),         # धेनूस्/ऊः → धेनु

        "INS;SG": lambda s: (remove_any_suffix(s, ('्वा',))[0] + 'ु'),    # धेन्वा → धेनु
        "INS;DU": lambda s: remove_any_suffix(s, ('भ्याम्',))[0],         # धेनुभ्याम् → धेनु
        "INS;PL": lambda s: remove_any_suffix(s, BHIH)[0],                # धेनुभिस्/भिः → धेनु

        "DAT;SG": lambda s: (remove_any_suffix(s, ('वे',))[0] + 'ु'),     # धेनवे → धेनु
        "DAT;DU": lambda s: remove_any_suffix(s, ('भ्याम्',))[0],         # धेनुभ्याम् → धेनु
        "DAT;PL": lambda s: remove_any_suffix(s, BHYAH)[0],               # धेनुभ्यस्/भ्यः → धेनु

        "ABL;SG": lambda s: (remove_any_suffix(s, OH)[0] + 'ु'),          # धेनोस्/ोः → धेनु
        "ABL;DU": lambda s: remove_any_suffix(s, ('भ्याम्',))[0],         # धेनुभ्याम् → धेनु
        "ABL;PL": lambda s: remove_any_suffix(s, BHYAH)[0],               # धेनुभ्यस्/भ्यः → धेनु

        "GEN;SG": lambda s: (remove_any_suffix(s, OH)[0] + 'ु'),          # धेनोस्/ोः → धेनु
        "GEN;DU": lambda s: (remove_any_suffix(s, VOH)[0] + 'ु'),         # धेन्वोस्/्वोः → धेनु
        "GEN;PL": lambda s: (remove_any_suffix(s, ('ूनाम्',))[0] + 'ु'),  # धेनूनाम् → धेनु

        "LOC;SG": lambda s: (remove_any_suffix(s, ('ौ',))[0] + 'ु'),      # धेनौ → धेनु
        "LOC;DU": lambda s: (remove_any_suffix(s, VOH)[0] + 'ु'),         # धेन्वोस्/्वोः → धेनु
        "LOC;PL": lambda s: remove_any_suffix(s, ('षु',))[0],             # धेनुषु → धेनु
    },
    "s-stem-neut": {
        "NOM;SG":   lambda s: s.removesuffix('ः') + 'स्',   # मनः -> मनस्
        "NOM;DU":   lambda s: s.removesuffix('सी') + 'स्',   # मनसी -> मनस्
        "NOM;PL":   lambda s: s.removesuffix('ांसि') + 'स्',  # मनांसि -> मनस्
        "VOC;SG":   lambda s: s.removesuffix('ः') + 'स्',   # मनः -> मनस्
        "VOC;DU":   lambda s: s.removesuffix('सी') + 'स्',   # मनसी -> मनस्
        "VOC;PL":   lambda s: s.removesuffix('ांसि') + 'स्',  # मनांसि -> मनस्
        "ACC;SG":   lambda s: s.removesuffix('ः') + 'स्',   # मनः -> मनस्
        "ACC;DU":   lambda s: s.removesuffix('सी') + 'स्',   # मनसी -> मनस्
        "ACC;PL":   lambda s: s.removesuffix('ांसि') + 'स्',  # मनांसि -> मनस्
        "INS;SG":   lambda s: s.removesuffix('सा') + 'स्',   # मनसा -> मनस्
        "INS;DU":   lambda s: s.removesuffix('ोभ्याम्') + 'स्', # मनोभ्याम् -> मनस्
        "INS;PL":   lambda s: s.removesuffix('ोभिः') + 'स्',  # मनोभिः -> मनस्
        "DAT;SG":   lambda s: s.removesuffix('से') + 'स्',   # मनसे -> मनस्
        "DAT;DU":   lambda s: s.removesuffix('ोभ्याम्') + 'स्', # मनोभ्याम् -> मनस्
        "DAT;PL":   lambda s: s.removesuffix('ोभ्यः') + 'स्', # मनोभ्यः -> मनस्
        "ABL;SG":   lambda s: s.removesuffix('सः') + 'स्',   # मनसः -> मनस्
        "ABL;DU":   lambda s: s.removesuffix('ोभ्याम्') + 'स्', # मनोभ्याम् -> मनस्
        "ABL;PL":   lambda s: s.removesuffix('ोभ्यः') + 'स्', # मनोभ्यः -> मनस्
        "GEN;SG":   lambda s: s.removesuffix('सः') + 'स्',   # मनसः -> मनस्
        "GEN;DU":   lambda s: s.removesuffix('सोः') + 'स्',   # मनसोः -> मनस्
        "GEN;PL":   lambda s: s.removesuffix('साम्') + 'स्',  # मनसाम् -> मनस्
        "LOC;SG":   lambda s: s.removesuffix('सि') + 'स्',   # मनसि -> मनस्
        "LOC;DU":   lambda s: s.removesuffix('सोः') + 'स्',   # मनसोः -> मनस्
        "LOC;PL":   lambda s: s.removesuffix('ःसु') + 'स्',   # मनःसु -> मनस्
    },
    "s-stem-fem": {
        "NOM;SG":   lambda s: s.removesuffix('ाः') + 'स्',   # उषाः -> उषस्
        "NOM;DU":   lambda s: s.removesuffix('ासौ') + 'स्',  # उषासौ -> उषस्
        "NOM;PL":   lambda s: s.removesuffix('ासः') + 'स्',  # उषासः -> उषस्
        "VOC;SG":   lambda s: s.removesuffix('ाः') + 'स्',   # उषाः -> उषस्
        "VOC;DU":   lambda s: s.removesuffix('ासौ') + 'स्',  # उषासौ -> उषस्
        "VOC;PL":   lambda s: s.removesuffix('ासः') + 'स्',  # उषासः -> उषस्
        "ACC;SG":   lambda s: s.removesuffix('सम्') + 'स्',  # उषसम् -> उषस्
        "ACC;DU":   lambda s: s.removesuffix('ासौ') + 'स्',  # उषासौ -> उषस्
        "ACC;PL":   lambda s: s.removesuffix('सः') + 'स्',   # उषसः -> उषस्
        "INS;SG":   lambda s: s.removesuffix('सा') + 'स्',   # उषसा -> उषस्
        "INS;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'स्', # उषद्भ्याम् -> उषस्
        "INS;PL":   lambda s: s.removesuffix('द्भिः') + 'स्',  # उषद्भिः -> उषस्
        "DAT;SG":   lambda s: s.removesuffix('से') + 'स्',   # उषसे -> उषस्
        "DAT;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'स्', # उषद्भ्याम् -> उषस्
        "DAT;PL":   lambda s: s.removesuffix('द्भ्यः') + 'स्', # उषद्भ्यः -> उषस् (Corrected)
        "ABL;SG":   lambda s: s.removesuffix('सः') + 'स्',   # उषसः -> उषस्
        "ABL;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'स्', # उषद्भ्याम् -> उषस्
        "ABL;PL":   lambda s: s.removesuffix('द्भ्यः') + 'स्', # उषद्भ्यः -> उषस् (CorrectED)
        "GEN;SG":   lambda s: s.removesuffix('सः') + 'स्',   # उषसः -> उषस्
        "GEN;DU":   lambda s: s.removesuffix('सोः') + 'स्',   # उषसोः -> उषस्
        "GEN;PL":   lambda s: s.removesuffix('साम्') + 'स्',  # उषसाम् -> उषस्
        "LOC;SG":   lambda s: s.removesuffix('सि') + 'स्',   # उषसि -> उषस्
        "LOC;DU":   lambda s: s.removesuffix('सोः') + 'स्',   # उषसोः -> उषस्
        "LOC;PL":   lambda s: s.removesuffix('ःसु') + 'स्',   # उषःसु -> उषस्
    },
    "t-stem-masc": {
        "NOM;SG":   lambda s: s,                         # मरुत् -> मरुत्
        "NOM;DU":   lambda s: s.removesuffix('तौ') + 'त्',  # मरुतौ -> मरुत्
        "NOM;PL":   lambda s: s.removesuffix('तः') + 'त्',  # मरुतः -> मरुत्
        "VOC;SG":   lambda s: s,                         # मरुत् -> मरुत्
        "VOC;DU":   lambda s: s.removesuffix('तौ') + 'त्',  # मरुतौ -> मरुत्
        "VOC;PL":   lambda s: s.removesuffix('तः') + 'त्',  # मरुतः -> मरुत्
        "ACC;SG":   lambda s: s.removesuffix('तम्') + 'त्',  # मरुतम् -> मरुत्
        "ACC;DU":   lambda s: s.removesuffix('तौ') + 'त्',  # मरुतौ -> मरुत्
        "ACC;PL":   lambda s: s.removesuffix('तः') + 'त्',  # मरुतः -> मरुत्
        "INS;SG":   lambda s: s.removesuffix('ता') + 'त्',  # मरुता -> मरुत्
        "INS;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # मरुद्भ्याम् -> मरुत्
        "INS;PL":   lambda s: s.removesuffix('द्भिः') + 'त्',  # मरुद्भिः -> मरुत्
        "DAT;SG":   lambda s: s.removesuffix('ते') + 'त्',  # मरुते -> मरुत्
        "DAT;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # मरुद्भ्याम् -> मरुत्
        "DAT;PL":   lambda s: s.removesuffix('द्भ्यः') + 'त्', # मरुद्भ्यः -> मरुत्
        "ABL;SG":   lambda s: s.removesuffix('तः') + 'त्',  # मरुतः -> मरुत्
        "ABL;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # मरुद्भ्याम् -> मरुत्
        "ABL;PL":   lambda s: s.removesuffix('द्भ्यः') + 'त्', # मरुद्भ्यः -> मरुत्
        "GEN;SG":   lambda s: s.removesuffix('तः') + 'त्',  # मरुतः -> मरुत्
        "GEN;DU":   lambda s: s.removesuffix('तोः') + 'त्',  # मरुतोः -> मरुत्
        "GEN;PL":   lambda s: s.removesuffix('ताम्') + 'त्',  # मरुताम् -> मरुत्
        "LOC;SG":   lambda s: s.removesuffix('ति') + 'त्',  # मरुति -> मरुत्
        "LOC;DU":   lambda s: s.removesuffix('तोः') + 'त्',  # मरुतोः -> मरुत्
        "LOC;PL":   lambda s: s.removesuffix('त्सु') + 'त्', # मरुत्सु -> मरुत्
    },
    "d-stem-fem": {
        "NOM;SG":   lambda s: s.removesuffix('त्') + 'द्',  # आपत् -> आपद्
        "NOM;DU":   lambda s: s.removesuffix('दौ') + 'द्',  # आपदौ -> आपद्
        "NOM;PL":   lambda s: s.removesuffix('दः') + 'द्',  # आपदः -> आपद्
        "VOC;SG":   lambda s: s.removesuffix('त्') + 'द्',  # आपत् -> आपद्
        "VOC;DU":   lambda s: s.removesuffix('दौ') + 'द्',  # आपदौ -> आपद्
        "VOC;PL":   lambda s: s.removesuffix('दः') + 'द्',  # आपदः -> आपद्
        "ACC;SG":   lambda s: s.removesuffix('दम्') + 'द्',  # आपदम् -> आपद्
        "ACC;DU":   lambda s: s.removesuffix('दौ') + 'द्',  # आपदौ -> आपद्
        "ACC;PL":   lambda s: s.removesuffix('दः') + 'द्',  # आपदः -> आपद्
        "INS;SG":   lambda s: s.removesuffix('दा') + 'द्',  # आपदा -> आपद्
        "INS;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'द्', # आपद्भ्याम् -> आपद्
        "INS;PL":   lambda s: s.removesuffix('द्भिः') + 'द्',  # आपद्भिः -> आपद्
        "DAT;SG":   lambda s: s.removesuffix('दे') + 'द्',  # आपदे -> आपद्
        "DAT;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'द्', # आपद्भ्याम् -> आपद्
        "DAT;PL":   lambda s: s.removesuffix('द्भ्यः') + 'द्', # आपद्भ्यः -> आपद्
        "ABL;SG":   lambda s: s.removesuffix('दः') + 'द्',  # आपदः -> आपद्
        "ABL;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'द्', # आपद्भ्याम् -> आपद्
        "ABL;PL":   lambda s: s.removesuffix('द्भ्यः') + 'द्', # आपद्भ्यः -> आपद्
        "GEN;SG":   lambda s: s.removesuffix('दः') + 'द्',  # आपदः -> आपद्
        "GEN;DU":   lambda s: s.removesuffix('दोः') + 'द्',  # आपदोः -> आपद्
        "GEN;PL":   lambda s: s.removesuffix('दाम्') + 'द्',  # आपदाम् -> आपद्
        "LOC;SG":   lambda s: s.removesuffix('दि') + 'द्',  # आपदि -> आपद्
        "LOC;DU":   lambda s: s.removesuffix('दोः') + 'द्',  # आपदोः -> आपद्
        "LOC;PL":   lambda s: s.removesuffix('त्सु') + 'द्', # आपत्सु -> आपद्
    },
    "t-stem-neut": {
        "NOM;SG":   lambda s: s,                         # जगत् -> जगत्
        "NOM;DU":   lambda s: s.removesuffix('न्ती') + 'त्', # जगन्ती -> जगत्
        "NOM;PL":   lambda s: s.removesuffix('न्ति') + 'त्', # जगन्ति -> जगत्
        "VOC;SG":   lambda s: s,                         # जगत् -> जगत्
        "VOC;DU":   lambda s: s.removesuffix('न्ती') + 'त्', # जगन्ती -> जगत्
        "VOC;PL":   lambda s: s.removesuffix('न्ति') + 'त्', # जगन्ति -> जगत्
        "ACC;SG":   lambda s: s,                         # जगत् -> जगत्
        "ACC;DU":   lambda s: s.removesuffix('न्ती') + 'त्', # जगन्ती -> जगत्
        "ACC;PL":   lambda s: s.removesuffix('न्ति') + 'त्', # जगन्ति -> जगत्
        "INS;SG":   lambda s: s.removesuffix('ता') + 'त्',  # जगता -> जगत्
        "INS;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # जगद्भ्याम् -> जगत्
        "INS;PL":   lambda s: s.removesuffix('द्भिः') + 'त्',  # जगद्भिः -> जगत्
        "DAT;SG":   lambda s: s.removesuffix('ते') + 'त्',  # जगते -> जगत्
        "DAT;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # जगद्भ्याम् -> जगत्
        "DAT;PL":   lambda s: s.removesuffix('द्भ्यः') + 'त्', # जगद्भ्यः -> जगत्
        "ABL;SG":   lambda s: s.removesuffix('तः') + 'त्',  # जगतः -> जगत्
        "ABL;DU":   lambda s: s.removesuffix('द्भ्याम्') + 'त्', # जगद्भ्याम् -> जगत्
        "ABL;PL":   lambda s: s.removesuffix('द्भ्यः') + 'त्', # जगद्भ्यः -> जगत्
        "GEN;SG":   lambda s: s.removesuffix('तः') + 'त्',  # जगतः -> जगत्
        "GEN;DU":   lambda s: s.removesuffix('तोः') + 'त्',  # जगतोः -> जगत्
        "GEN;PL":   lambda s: s.removesuffix('ताम्') + 'त्',  # जगताम् -> जगत्
        "LOC;SG":   lambda s: s.removesuffix('ति') + 'त्',  # जगति -> जगत्
        "LOC;DU":   lambda s: s.removesuffix('तोः') + 'त्',  # जगतोः -> जगत्
        "LOC;PL":   lambda s: s.removesuffix('त्सु') + 'त्', # जगत्सु -> जगत्
    },
    "c-stem-fem": {
        "NOM;SG":   lambda s: s.removesuffix('क्') + 'च्',  # वाक् -> वाच्
        "NOM;DU":   lambda s: s.removesuffix('चौ') + 'च्',  # वाचौ -> वाच्
        "NOM;PL":   lambda s: s.removesuffix('चः') + 'च्',  # वाचः -> वाच्
        "VOC;SG":   lambda s: s.removesuffix('क्') + 'च्',  # वाक् -> वाच्
        "VOC;DU":   lambda s: s.removesuffix('चौ') + 'च्',  # वाचौ -> वाच्
        "VOC;PL":   lambda s: s.removesuffix('चः') + 'च्',  # वाचः -> वाच्
        "ACC;SG":   lambda s: s.removesuffix('चम्') + 'च्',  # वाचम् -> वाच्
        "ACC;DU":   lambda s: s.removesuffix('चौ') + 'च्',  # वाचौ -> वाच्
        "ACC;PL":   lambda s: s.removesuffix('चः') + 'च्',  # वाचः (Corrected) -> वाच्
        "INS;SG":   lambda s: s.removesuffix('चा') + 'च्',  # वाचा -> वाच्
        "INS;DU":   lambda s: s.removesuffix('ग्भ्याम्') + 'च्', # वाग्भ्याम् -> वाच्
        "INS;PL":   lambda s: s.removesuffix('ग्भिः') + 'च्',  # वाग्भिः -> वाच्
        "DAT;SG":   lambda s: s.removesuffix('चे') + 'च्',  # वाचे -> वाच्
        "DAT;DU":   lambda s: s.removesuffix('ग्भ्याम्') + 'च्', # वाग्भ्याम् -> वाच्
        "DAT;PL":   lambda s: s.removesuffix('ग्भ्यः') + 'च्', # वाग्भ्यः -> वाच्
        "ABL;SG":   lambda s: s.removesuffix('चः') + 'च्',  # वाचः -> वाच्
        "ABL;DU":   lambda s: s.removesuffix('ग्भ्याम्') + 'च्', # वाग्भ्याम् -> वाच्
        "ABL;PL":   lambda s: s.removesuffix('ग्भ्यः') + 'च्', # वाग्भ्यः -> वाच्
        "GEN;SG":   lambda s: s.removesuffix('चः') + 'च्',  # वाचः -> वाच्
        "GEN;DU":   lambda s: s.removesuffix('चोः') + 'च्',  # वाचोः -> वाच्
        "GEN;PL":   lambda s: s.removesuffix('चाम्') + 'च्',  # वाचाम् -> वाच्
        "LOC;SG":   lambda s: s.removesuffix('चि') + 'च्',  # वाचि -> वाच्
        "LOC;DU":   lambda s: s.removesuffix('चोः') + 'च्',  # वाचोः -> वाच्
        "LOC;PL":   lambda s: s.removesuffix('क्षु') + 'च्', # वाक्षु -> वाच्
    },
    "ṛ-stem-masc-kin": { # NEW CLASS
        "NOM;SG":   lambda s: s.removesuffix('ता') + 'तृ',   # पिता -> पितृ
        "NOM;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # पितरौ -> पितृ
        "NOM;PL":   lambda s: s.removesuffix('तरः') + 'तृ',   # पितरः -> पितृ
        "VOC;SG":   lambda s: s.removesuffix('तः') + 'तृ',   # पितः -> पितृ
        "VOC;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # पितरौ -> पितृ
        "VOC;PL":   lambda s: s.removesuffix('तरः') + 'तृ',   # पितरः -> पितृ
        "ACC;SG":   lambda s: s.removesuffix('तरम्') + 'तृ',   # पितरम् -> पितृ
        "ACC;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # पितरौ -> पितृ
        "ACC;PL":   lambda s: s.removesuffix('ॄन्') + 'ृ',   # पितॄन् -> पितृ
        "INS;SG":   lambda s: s.removesuffix('त्रा') + 'तृ',   # पित्रा -> पितृ
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # पितृभ्याम् -> पितृ
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # पितृभिः -> पितृ
        "DAT;SG":   lambda s: s.removesuffix('त्रे') + 'तृ',   # पित्रे -> पितृ
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # पितृभ्याम् -> पितृ
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # पितृभ्यः -> पितृ
        "ABL;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # पितुः -> पितृ
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # पितृभ्याम् -> पितृ
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # पितृभ्यः -> पितृ
        "GEN;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # पितुः -> पितृ
        "GEN;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # पित्रोः -> पितृ
        "GEN;PL":   lambda s: s.removesuffix('ॄणाम्') + 'ृ', # पितॄणाम् -> पितृ
        "LOC;SG":   lambda s: s.removesuffix('तरि') + 'तृ',   # पितरि -> पितृ
        "LOC;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # पित्रोः -> पितृ
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # पितृषु -> पितृ
    },
    "ṛ-stem-masc-agent": { # NEW CLASS
        "NOM;SG":   lambda s: s.removesuffix('ता') + 'तृ',   # नेता -> नेतृ
        "NOM;DU":   lambda s: s.removesuffix('तारौ') + 'तृ',  # नेतारौ -> नेतृ
        "NOM;PL":   lambda s: s.removesuffix('तारः') + 'तृ',  # नेतारः -> नेतृ
        "VOC;SG":   lambda s: s.removesuffix('तः') + 'तृ',   # नेतः -> नेतृ
        "VOC;DU":   lambda s: s.removesuffix('तारौ') + 'तृ',  # नेतारौ -> नेतृ
        "VOC;PL":   lambda s: s.removesuffix('तारः') + 'तृ',  # नेतारः -> नेतृ
        "ACC;SG":   lambda s: s.removesuffix('तारम्') + 'तृ',  # नेतारम् -> नेतृ
        "ACC;DU":   lambda s: s.removesuffix('तारौ') + 'तृ',  # नेतारौ -> नेतृ
        "ACC;PL":   lambda s: s.removesuffix('ॄन्') + 'ृ',   # नेतॄन् -> नेतृ
        "INS;SG":   lambda s: s.removesuffix('त्रा') + 'तृ',   # नेत्रा -> नेतृ
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # नेतृभ्याम् -> नेतृ
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # नेतृभिः -> नेतृ
        "DAT;SG":   lambda s: s.removesuffix('त्रे') + 'तृ',   # नेत्रे -> नेतृ
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # नेतृभ्याम् -> नेतृ
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # नेतृभ्यः -> नेतृ
        "ABL;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # नेतुः -> नेतृ
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # नेतृभ्याम् -> नेतृ
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # नेतृभ्यः -> नेतृ
        "GEN;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # नेतुः -> नेतृ
        "GEN;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # नेत्रोः -> नेतृ
        "GEN;PL":   lambda s: s.removesuffix('ॄणाम्') + 'ृ', # नेतॄणाम् -> नेतृ
        "LOC;SG":   lambda s: s.removesuffix('तरि') + 'तृ',   # नेतरि -> नेतृ
        "LOC;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # नेत्रोः -> नेतृ
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # नेतृषु -> नेतृ
    },
    "ṛ-stem-fem-kin": {
        "NOM;SG":   lambda s: s.removesuffix('ता') + 'तृ',   # माता -> मातृ
        "NOM;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # मातरौ -> मातृ
        "NOM;PL":   lambda s: s.removesuffix('तरः') + 'तृ',   # मातरः -> मातृ
        "VOC;SG":   lambda s: s.removesuffix('तः') + 'तृ',   # मातः -> मातृ
        "VOC;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # मातरौ -> मातृ
        "VOC;PL":   lambda s: s.removesuffix('तरः') + 'तृ',   # मातरः -> मातृ
        "ACC;SG":   lambda s: s.removesuffix('तरम्') + 'तृ',   # मातरम् -> मातृ
        "ACC;DU":   lambda s: s.removesuffix('तरौ') + 'तृ',   # मातरौ -> मातृ
        "ACC;PL":   lambda s: s.removesuffix('ॄः') + 'ृ',   # मातॄः -> मातृ
        "INS;SG":   lambda s: s.removesuffix('त्रा') + 'तृ',   # मात्रा -> मातृ
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # मातृभ्याम् -> मातृ
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # मातृभिः -> मातृ
        "DAT;SG":   lambda s: s.removesuffix('त्रे') + 'तृ',   # मात्रे -> मातृ
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # मातृभ्याम् -> मातृ
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # मातृभ्यः -> मातृ
        "ABL;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # मातुः -> मातृ
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # मातृभ्याम् -> मातृ
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # मातृभ्यः -> मातृ
        "GEN;SG":   lambda s: s.removesuffix('तुः') + 'तृ',   # मातुः -> मातृ
        "GEN;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # मात्रोः -> मातृ
        "GEN;PL":   lambda s: s.removesuffix('ॄणाम्') + 'ृ', # मातॄणाम् -> मातृ
        "LOC;SG":   lambda s: s.removesuffix('तरि') + 'तृ',   # मातरि -> मातृ
        "LOC;DU":   lambda s: s.removesuffix('त्रोः') + 'तृ',   # मात्रोः -> मातृ
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # मातृषु -> मातृ
    },
    "an-stem-masc": {
        "NOM;SG":   lambda s: s.removesuffix('ा') + 'न्',   # राजा -> राजन्
        "NOM;DU":   lambda s: s.removesuffix('ानौ') + 'न्',   # राजानौ -> राजन्
        "NOM;PL":   lambda s: s.removesuffix('ानः') + 'न्',   # राजानः -> राजन्
        "VOC;SG":   lambda s: s,                         # राजन् -> राजन्
        "VOC;DU":   lambda s: s.removesuffix('ानौ') + 'न्',   # राजानौ -> राजन्
        "VOC;PL":   lambda s: s.removesuffix('ानः') + 'न्',   # राजानः -> राजन्
        "ACC;SG":   lambda s: s.removesuffix('ानम्') + 'न्',   # राजानम् -> राजन्
        "ACC;DU":   lambda s: s.removesuffix('ानौ') + 'न्',   # राजानौ -> राजन्
        "ACC;PL":   lambda s: s.removesuffix('ज्ञः') + 'जन्',  # राज्ञः -> राजन्
        "INS;SG":   lambda s: s.removesuffix('ज्ञा') + 'जन्',  # राज्ञा -> राजन्
        "INS;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # राजभ्याम् -> राजन्
        "INS;PL":   lambda s: s.removesuffix('भिः') + 'न्',   # राजभिः -> राजन्
        "DAT;SG":   lambda s: s.removesuffix('ज्ञे') + 'जन्',  # राज्ञे -> राजन्
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # राजभ्याम् -> राजन्
        "DAT;PL":   lambda s: s.removesuffix('भ्यः') + 'न्',  # राजभ्यः -> राजन्
        "ABL;SG":   lambda s: s.removesuffix('ज्ञः') + 'जन्',  # राज्ञः -> राजन्
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # राजभ्याम् -> राजन्
        "ABL;PL":   lambda s: s.removesuffix('भ्यः') + 'न्',  # राजभ्यः -> राजन्
        "GEN;SG":   lambda s: s.removesuffix('ज्ञः') + 'जन्',  # राज्ञः -> राजन्
        "GEN;DU":   lambda s: s.removesuffix('ज्ञोः') + 'जन्',  # राज्ञोः -> राजन्
        "GEN;PL":   lambda s: s.removesuffix('ज्ञाम्') + 'जन्',  # राज्ञाम् -> राजन्
        "LOC;SG":   lambda s: s.removesuffix('ज्ञि') + 'जन्',  # राज्ञि -> राजन्
        "LOC;DU":   lambda s: s.removesuffix('ज्ञोः') + 'जन्',  # राज्ञोः -> राजन्
        "LOC;PL":   lambda s: s.removesuffix('सु') + 'न्',   # राजसु -> राजन्
    },
    "an-stem-neut": {
        "NOM;SG":   lambda s: s + 'न्',                    # नाम -> नामन्
        "NOM;DU":   lambda s: s.removesuffix('म्नी') + 'मन्', # नाम्नी -> नामन्
        "NOM;PL":   lambda s: s.removesuffix('मानि') + 'मन्', # नामानि -> नामन्
        "VOC;SG":   lambda s: s + 'न्',                    # नाम -> नामन्
        "VOC;DU":   lambda s: s.removesuffix('म्नी') + 'मन्', # नाम्नी -> नामन्
        "VOC;PL":   lambda s: s.removesuffix('मानि') + 'मन्', # नामानि -> नामन्
        "ACC;SG":   lambda s: s + 'न्',                    # नाम -> नामन्
        "ACC;DU":   lambda s: s.removesuffix('म्नी') + 'मन्', # नाम्नी -> नामन्
        "ACC;PL":   lambda s: s.removesuffix('मानि') + 'मन्', # नामानि -> नामन्
        "INS;SG":   lambda s: s.removesuffix('म्ना') + 'मन्', # नाम्ना -> नामन्
        "INS;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # नामभ्याम् -> नामन्
        "INS;PL":   lambda s: s.removesuffix('भिः') + 'न्',   # नामभिः -> नामन्
        "DAT;SG":   lambda s: s.removesuffix('म्ने') + 'मन्', # नाम्ने -> नामन्
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # नामभ्याम् -> नामन्
        "DAT;PL":   lambda s: s.removesuffix('भ्यः') + 'न्',  # नामभ्यः -> नामन्
        "ABL;SG":   lambda s: s.removesuffix('म्नः') + 'मन्', # नाम्नः -> नामन्
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # नामभ्याम् -> नामन्
        "ABL;PL":   lambda s: s.removesuffix('भ्यः') + 'न्',  # नामभ्यः -> नामन्
        "GEN;SG":   lambda s: s.removesuffix('म्नः') + 'मन्', # नाम्नः -> नामन्
        "GEN;DU":   lambda s: s.removesuffix('म्नोः') + 'मन्', # नाम्नोः -> नामन्
        "GEN;PL":   lambda s: s.removesuffix('म्नाम्') + 'मन्', # नाम्नाम् -> नामन्
        "LOC;SG":   lambda s: s.removesuffix('म्नि') + 'मन्', # नाम्नि -> नामन्
        "LOC;DU":   lambda s: s.removesuffix('म्नोः') + 'मन्', # नाम्नोः -> नामन्
        "LOC;PL":   lambda s: s.removesuffix('सु') + 'न्',   # नामसु -> नामन्
    },
    "in-stem-masc": {
        "NOM;SG":   lambda s: s.removesuffix('ी') + 'िन्',  # योगी -> योगिन्
        "NOM;DU":   lambda s: s.removesuffix('नौ') + 'न्',  # योगिनौ -> योगिन्
        "NOM;PL":   lambda s: s.removesuffix('नः') + 'न्',  # योगिनः -> योगिन्
        "VOC;SG":   lambda s: s,                         # योगिन् -> योगिन्
        "VOC;DU":   lambda s: s.removesuffix('नौ') + 'न्',  # योगिनौ -> योगिन्
        "VOC;PL":   lambda s: s.removesuffix('नः') + 'न्',  # योगिनः -> योगिन्
        "ACC;SG":   lambda s: s.removesuffix('नम्') + 'न्',  # योगिनम् -> योगिन्
        "ACC;DU":   lambda s: s.removesuffix('नौ') + 'न्',  # योगिनौ -> योगिन्
        "ACC;PL":   lambda s: s.removesuffix('नः') + 'न्',  # योगिनः -> योगिन्
        "INS;SG":   lambda s: s.removesuffix('ना') + 'न्',  # योगिना -> योगिन्
        "INS;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # योगिभ्याम् -> योगिन् (FIXED)
        "INS;PL":   lambda s: s.removesuffix('भिः') + 'न्',  # योगिभिः -> योगिन् (FIXED)
        "DAT;SG":   lambda s: s.removesuffix('ने') + 'न्',  # योगिने -> योगिन्
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # योगिभ्याम् -> योगिन् (FIXED)
        "DAT;PL":   lambda s: s.removesuffix('भ्यः') + 'न्', # योगिभ्यः -> योगिन् (FIXED)
        "ABL;SG":   lambda s: s.removesuffix('नः') + 'न्',  # योगिनः -> योगिन्
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्') + 'न्', # योगिभ्याम् -> योगिन् (FIXED)
        "ABL;PL":   lambda s: s.removesuffix('भ्यः') + 'न्', # योगिभ्यः -> योगिन् (FIXED)
        "GEN;SG":   lambda s: s.removesuffix('नः') + 'न्',  # योगिनः -> योगिन्
        "GEN;DU":   lambda s: s.removesuffix('नोः') + 'न्',  # योगिनोः -> योगिन्
        "GEN;PL":   lambda s: s.removesuffix('नाम्') + 'न्',  # योगिनाम् -> योगिन्
        "LOC;SG":   lambda s: s.removesuffix('नि') + 'न्',  # योगिनि -> योगिन्
        "LOC;DU":   lambda s: s.removesuffix('नोः') + 'न्',  # योगिनोः -> योगिन्
        "LOC;PL":   lambda s: s.removesuffix('षु') + 'न्',   # योगिषु -> योगिन्
    },
    "go-fem": {
        "NOM;SG":   lambda s: s.replace('ौः', 'ो'),  # गौः -> गो
        "NOM;DU":   lambda s: s.replace('ावौ', 'ो'),  # गावौ -> गो
        "NOM;PL":   lambda s: s.replace('ावः', 'ो'),  # गावः -> गो
        "VOC;SG":   lambda s: s.replace('ौ', 'ो'),   # गौ -> गो
        "VOC;DU":   lambda s: s.replace('ावौ', 'ो'),  # गावौ -> गो
        "VOC;PL":   lambda s: s.replace('ावः', 'ो'),  # गावः -> गो
        "ACC;SG":   lambda s: s.replace('ाम्', 'ो'),   # गाम् -> गो
        "ACC;DU":   lambda s: s.replace('ावौ', 'ो'),  # गावौ -> गो
        "ACC;PL":   lambda s: s.replace('ाः', 'ो'),   # गाः -> गो
        "INS;SG":   lambda s: s.replace('वा', 'ो'),   # गवा -> गो
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # गोभ्याम् -> गो
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # गोभिः -> गो
        "DAT;SG":   lambda s: s.replace('वे', 'ो'),   # गवे -> गो
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # गोभ्याम् -> गो
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # गोभ्यः -> गो
        "ABL;SG":   lambda s: s.removesuffix('ः'),     # गोः -> गो
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # गोभ्याम् -> गो
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # गोभ्यः -> गो
        "GEN;SG":   lambda s: s.removesuffix('ः'),     # गोः -> गो
        "GEN;DU":   lambda s: s.replace('वोः', 'ो'),   # गवोः -> गो
        "GEN;PL":   lambda s: s.replace('वाम्', 'ो'),  # गवाम् -> गो
        "LOC;SG":   lambda s: s.replace('वि', 'ो'),   # गवि -> गो
        "LOC;DU":   lambda s: s.replace('वोः', 'ो'),   # गवोः -> गो
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # गोषु -> गो
    },
    "nau-fem": {
        "NOM;SG":   lambda s: s.removesuffix('ः'),     # नौः -> नौ
        "NOM;DU":   lambda s: s.replace('ावौ', 'ौ'),  # नावौ -> नौ
        "NOM;PL":   lambda s: s.replace('ावः', 'ौ'),  # नावः -> नौ
        "VOC;SG":   lambda s: s,                      # नौ -> नौ
        "VOC;DU":   lambda s: s.replace('ावौ', 'ौ'),  # नावौ -> नौ
        "VOC;PL":   lambda s: s.replace('ावः', 'ौ'),  # नावः -> नौ
        "ACC;SG":   lambda s: s.replace('ावम्', 'ौ'),  # नावम् -> नौ
        "ACC;DU":   lambda s: s.replace('ावौ', 'ौ'),  # नावौ -> नौ
        "ACC;PL":   lambda s: s.replace('ावः', 'ौ'),  # नावः -> नौ
        "INS;SG":   lambda s: s.replace('ावा', 'ौ'),  # नावा -> नौ
        "INS;DU":   lambda s: s.removesuffix('भ्याम्'), # नौभ्याम् -> नौ
        "INS;PL":   lambda s: s.removesuffix('भिः'),  # नौभिः -> नौ
        "DAT;SG":   lambda s: s.replace('ावे', 'ौ'),  # नावे -> नौ
        "DAT;DU":   lambda s: s.removesuffix('भ्याम्'), # नौभ्याम् -> नौ
        "DAT;PL":   lambda s: s.removesuffix('भ्यः'), # नौभ्यः -> नौ
        "ABL;SG":   lambda s: s.replace('ावः', 'ौ'),  # नावः -> नौ
        "ABL;DU":   lambda s: s.removesuffix('भ्याम्'), # नौभ्याम् -> नौ
        "ABL;PL":   lambda s: s.removesuffix('भ्यः'), # नौभ्यः -> नौ
        "GEN;SG":   lambda s: s.replace('ावः', 'ौ'),  # नावः -> नौ
        "GEN;DU":   lambda s: s.replace('ावोः', 'ौ'),  # नावोः -> नौ
        "GEN;PL":   lambda s: s.replace('ावाम्', 'ौ'),  # नावाम् -> नौ
        "LOC;SG":   lambda s: s.replace('ावि', 'ौ'),  # नावि -> नौ
        "LOC;DU":   lambda s: s.replace('ावोः', 'ौ'),  # नावोः -> नौ
        "LOC;PL":   lambda s: s.removesuffix('षु'),    # नौषु -> नौ
    },
}


def get_declension_class(lemma: str, tag: str) -> Optional[str]:
    """
    Gets the declension class key from the lemma's final sound
    and the gender from the morphology tag.
    """
    gender = tag.split(';')[-1]

    # Consonant stems (must check first)
    if lemma.endswith('स्'): # मनस्, उषस्
        if gender == 'NEU': return "s-stem-neut"
        if gender == 'FEM': return "s-stem-fem"
        # Handle 'भानुस्' which is MASC but declines like 'u-stem'
        if gender == 'MASC': return "u-stem-masc" 
    if lemma.endswith('त्'): # मरुत्, जगत्
        if gender == 'MASC': return "t-stem-masc"
        if gender == 'NEU': return "t-stem-neut"
    if lemma.endswith('द्'): # आपद्
        return "d-stem-fem"
    if lemma.endswith('च्'): # वाच्
        return "c-stem-fem"
    if lemma.endswith('न्'): # राजन्, नामन्, योगिन्
        if lemma.endswith('िन्'): # योगिन्
            return "in-stem-masc"
        if lemma.endswith('न्'): # राजन्, नामन् (assuming -an)
            if gender == 'MASC': return "an-stem-masc"
            if gender == 'NEU': return "an-stem-neut"

    # Diphthongs
    if lemma.endswith('ो'): # गो
        return "go-fem"
    if lemma.endswith('ौ'): # नौ
        return "nau-fem"

    # Vowel stems (characters)
    if lemma.endswith('ा'): # सेना
        return "ā-stem-fem"
    if lemma.endswith('ी'): # नदी, धी
        if lemma == 'धी': # Explicit check for root-ī
             return "ī-stem-fem-root"
        return "ī-stem-fem-reg" # Default for other ī stems
    if lemma.endswith('ू'): # चमू
        return "ū-stem-fem"
    if lemma.endswith('ृ'): # पितृ, मातृ, नेतृ
        if gender == 'FEM': return "ṛ-stem-fem-kin"
        if gender == 'MASC':
            # Distinguish between kin and agent
            if lemma == 'पितृ': return "ṛ-stem-masc-kin"
            if lemma == 'नेतृ': return "ṛ-stem-masc-agent"
            return "ṛ-stem-masc-kin" # Default for kinship
    
    # Vowel stems (signs)
    if lemma.endswith('ि'): # अग्नि, वारि, मति, रयि
        if gender == 'MASC': return "i-stem-masc"
        if gender == 'NEU': return "i-stem-neut"
        if gender == 'FEM': return "i-stem-fem"
    if lemma.endswith('ु'): # धनु, अश्रु, धेनु, भानु
        if gender == 'MASC': return "u-stem-masc"
        if gender == 'NEU': return "u-stem-neut"
        if gender == 'FEM': return "u-stem-fem"

    # If no vowel sign, it's an 'a' stem
    # Check last char is not a virama (्) or other modifier
    if lemma[-1] not in 'ाीूृेैोौ्ंःिु':
        if gender == 'MASC': return "a-stem-masc"
        if gender == 'NEU': return "a-stem-neut"
        
    print(f"Warning: No class found for lemma '{lemma}' with gender '{gender}'")
    return None # No match


def parse_slot_from_tag(tag: str) -> Optional[str]:
    """
    Parses a morphology tag (e.g., 'N;MASC;NOM;SG') to get the
    slot (e.g., 'NOM;SG'). 
    """
    parts = tag.split(';')
    if len(parts) < 4:
        return None  # Invalid tag

    case_part = parts[1]
    num_part = parts[2]

    return f"{case_part};{num_part}"


def main(filename: str):
    """
    Processes the TSV file, applies reverse rules, and prints the result.
    """
    print(f"Processing file: {filename}\n")
    print(f"{'Lemma':<10} | {'Inflection':<14} | {'Slot':<12} | {'Parsed Stem':<10} | {'Correct':<7}")
    print("-" * 65)

    total_count = 0
    correct_count = 0
    failed_lemmas = set()

    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        
        for row in reader:
            if len(row) < 3:
                continue  # Skip empty or invalid lines
            
            lemma, inflected, tag = row
            
            slot = parse_slot_from_tag(tag) # Need slot for error check
            if not slot:
                print(f"Skipping line: Invalid tag '{tag}'")
                continue
            
            total_count += 1
            
            decl_class = get_declension_class(lemma, tag)
                
            # Get the specific reverse function for this class and slot
            rule = REVERSE_RULES.get(decl_class, {}).get(slot)
            if rule is None:
                print(f"Skipping lemma '{lemma}' (tag: {tag}): No rule defined.")
                failed_lemmas.add(lemma)
                continue
            recovered_stem = rule(inflected)
            is_correct = (recovered_stem == lemma)
            if is_correct:
                correct_count += 1
            
            print(f"{lemma:<10} | {inflected:<14} | {slot:<12} | {recovered_stem:<10} | {is_correct}")


    print("-" * 65)
    print(f"Total forms processed: {total_count}")
    print(f"Correctly recovered:   {correct_count}")
    if total_count > 0:
        accuracy = (correct_count / total_count) * 100
        print(f"Accuracy:              {accuracy:.2f}%")
    
    if failed_lemmas:
        print(f"\nLemmas with one or more failed recoveries:")
        for lem in sorted(list(failed_lemmas)):
            print(f"- {lem}")

if __name__ == "__main__":
    test_filename = "eda/sanskrit_nouns/data/sanskrit_nouns_test.tsv"
    main(test_filename)