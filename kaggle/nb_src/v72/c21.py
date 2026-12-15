# v30: keep the notebook output small (the output listing API is rate limited); keep submission.csv + run_manifest.json
import shutil
for _d in ['ice_pkg_cp313', 'ice_site', 'ice_work', 'gl_work', 'eng', 'work', 'smoke_comp', 'numba_cache', '__pycache__']:
    shutil.rmtree(os.path.join('/kaggle/working', _d), ignore_errors=True)
for _f in ['probe_core2.py', 'pc_runner.py', 'pc_lists.json', 'eng_lists.json', 'pool_runner.py', 'pool_lists.json']:
    try:
        os.remove(os.path.join('/kaggle/working', _f))
    except OSError:
        pass
print('working dir after cleanup:', sorted(os.listdir('/kaggle/working')))
