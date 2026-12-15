$sets = 'casmi26-scorer-v7-crossphys','casmi26-scorer-v9-fwdfrag','casmi26-scorer-v10-fwdfrag','casmi26-scorer-v11-isomercross','casmi26-scorer-v7-xinst','casmi26-scorers-training-code'
foreach ($d in $sets) {
  Write-Host ('== ' + $d)
  kaggle datasets download -d ('jnliang/' + $d) -p ('ext/jnliang__' + $d) --unzip 2>&1 | Select-Object -Last 2 | Write-Host
}
Write-Host 'ALL DONE'
