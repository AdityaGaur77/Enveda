# N2_STACK (overnight 12-11/12). Read BRIEF_1211.md first; all its rules hold.
Board 12-11 PENDING: p531sib, p531net, p531r2w, p531pst, p531sn (kaggle/<slug>). Held/built: p531isv, p531max,
p531r2d, p531r2x, p531r2c. Base p531r2b 0.535. Builder: kaggle/tools/build_1211.py, kaggle/tools/build_pst.py.
Job: prepare the "stack of winners" so main can build it in minutes once scores land.
 1. For each rule, list the exact cell/index and code it adds or changes, and which lists it can touch
    (mid/chal sets, skip logic, caps).
 2. Find conflicts when rules are stacked: two rules editing the same list, order effects, shared globals
    (e.g. st['r2b_changed'], submission_pre_c2probe.csv), cell index shifts. Known one: in p531max SIB runs after
    ISV and does not skip lists ISV already swapped. Write the minimal fix for each conflict.
 3. Write analysis/deepseek/n2_stack_builder.py: given a list of winning slugs, it builds kaggle-ready dir
    analysis/deepseek/work/stack_<name>/ (copy of p531r2b + chosen cells, id ditygr/casmi26-p531stk-cpu, no id_no,
    all dataset_sources, notebook < 1 MB, every code cell compiles). Test it on {sib,net,pst,isv} and on {r2d,isv}.
    Do NOT push. Report: analysis/deepseek/n2_stack.md (first line GO if the builder works).
