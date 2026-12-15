cd /c/Users/adity/Downloads/Enveda
while tasklist | grep -qi "^codex.exe" && [ ! -s analysis/outside/logs/codex1_last.txt ]; do sleep 60; done
codex exec -m gpt-5.6-luna -C "C:/Users/adity/Downloads/Enveda" -s workspace-write --skip-git-repo-check -o analysis/outside/logs/codex2_last.txt "Do the task in analysis/outside/TASK_CODEX2.md. Work in C:/Users/adity/Downloads/Enveda." > analysis/outside/logs/codex2.log 2>&1
echo CODEX2_EXIT; head -5 analysis/outside/codex_swap2.md 2>/dev/null; head -c 1500 analysis/outside/logs/codex2_last.txt
