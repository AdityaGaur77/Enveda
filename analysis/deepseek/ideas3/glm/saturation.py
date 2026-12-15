import pickle
import numpy as np

d = pickle.load(open(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/ideas3/glm/dump_npc.pkl', 'rb'))
P_all = np.concatenate([m['P'].ravel() for m in d['mols'].values()])
p = 1 / (1 + np.exp(-np.clip(P_all, -30, 30)))
c = np.abs(2 * p - 1)
print('logit |P|: median %.2f  p10 %.2f  p90 %.2f' % (np.median(np.abs(P_all)), np.percentile(np.abs(P_all), 10), np.percentile(np.abs(P_all), 90)))
print('confidence c=|2sig(P)-1|: median %.4f  frac>0.9 %.4f  frac>0.99 %.4f' % (np.median(c), (c > 0.9).mean(), (c > 0.99).mean()))
# set-bit density per candidate
Fd = np.concatenate([m['F'].ravel() for m in d['mols'].values()])
print('candidate bit density: mean %.4f (bits set per 2048: %.1f)' % (Fd.mean(), Fd.mean() * 2048))
