#!/bin/sh
# builds libklushim.so from a SuiteSparse checkout: ./build.sh /path/to/SuiteSparse
S=$1
gcc -O3 -fPIC -shared -o libklushim.so klu_shim.c $(ls $S/KLU/Source/klu_[a-y]*.c $S/KLU/Source/klu.c | grep -vE 'klu_(z|l|zl)[_.]') \
 $(ls $S/AMD/Source/amd_*.c | grep -vE 'amd_l[_0-9a-z]*\.c|amd_l') $S/AMD/Source/amd_l*.c \
 $(ls $S/BTF/Source/btf_*.c | grep -v btf_l_) $S/COLAMD/Source/colamd.c $S/SuiteSparse_config/SuiteSparse_config.c \
 -I$S/KLU/Include -I$S/AMD/Include -I$S/BTF/Include -I$S/COLAMD/Include -I$S/SuiteSparse_config -DNTIMER -DNCHOLMOD -lm
