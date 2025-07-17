#!/bin/zsh
#
BASE_ALIST="o,as,at,'emus,'etis,unt"
#
STEM_TEMPLATE="S_CVCCVCj"
# Duplicate this to get a larger population of vowel-final stems.
STEM_OTHER_TEMPLATES="S_CVCCV,S_CVCCV,S_CVCCV,S_CVCCV,S_CVCCV,S_CVCCV,S_CVCCV,S_CVCCV"
#
EXPLORE_UPDATES_SWITCH=10
NUM_ITER=20
#RULES="Deaccent,IambicReversal,Fronting,ReduceVowelAfterNonAccent,Fortition"
RULES="Deaccent,IambicReversal,Fronting,Fortition"
# See if this creates paradigms
RULES="${RULES},LatinVowelAssimilation,VowelDeletion"
RULES="${RULES},ReduceVowelAfterNonAccent"
VER="000"
VER="001"
VER="002"
THRESH=0.9
THRESH=0.6
DIALECT_DIFFERENT_STEMS=50
NUM_AGENTS=4
NUM_AGENTS=10
while getopts "a:d:e:n:N:o:r:s:v:t:" flag;
do
    case $flag in
	a)
	    AFFIX_LIST="${OPTARG}"
	    ;;
	d)
	    DIALECT_DIFFERENT_STEMS="${OPTARG}"
	    ;;
	e)
	    EXPLORE_UPDATES_SWITCH="${OPTARG}"
	    ;;
	n)
	    NUM_ITER="${OPTARG}"
	    ;;
	N)
	    NUM_AGENTS="${OPTARG}"
	    ;;
	o)
	    STEM_OTHER_TEMPLATES="${OPTARG}"
	    ;;
	r)
	    RULES="${OPTARG}"
	    ;;
	s)
	    STEM_TEMPLATE="${OPTARG}"
	    ;;
	v)
	    VER="${OPTARG}"
	    ;;
	t)
	    THRESH="${OPTARG}"
	    ;;
	\?)
	    echo Invalid option
	    ;;
    esac
done
OUTDIR="simulation_${VER}"
# All same:
AFFIX_LIST=$(echo ${BASE_ALIST}{1..${NUM_AGENTS}} | sed 's/[0-9]* /,/g' | sed 's/[0-9]*$//g')
echo AFFIX_LIST is ${AFFIX_LIST}
python3 simulation_main.py \
	--affix_list="${AFFIX_LIST}" \
	--stem_template="${STEM_TEMPLATE}" \
	--stem_other_templates="${STEM_OTHER_TEMPLATES}" \
	--dialect_different_stems="${DIALECT_DIFFERENT_STEMS}" \
	--explore_updates=tree \
	--explore_updates_switch="${EXPLORE_UPDATES_SWITCH}" \
	--min_prob_for_slot=0.00003 \
	--num_agents="${NUM_AGENTS}" \
	--num_dialects="${NUM_AGENTS}" \
	--num_iter="${NUM_ITER}" \
	--output_base="${OUTDIR}" \
	--probability_of_acceptance=0.05 \
	--rules="${RULES}" \
	--thresh="${THRESH}" \
	--split_affix_list_among_agents \
	--alsologtostderr
open "${OUTDIR}"/images_*/all_agents_*.png
