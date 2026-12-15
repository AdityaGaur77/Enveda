import lightgbm as lgb
m = lgb.Booster(model_file=r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/p524_kaggle_out/analog_src/analog_ranker3.txt')
print(m.feature_name())
print(m.num_feature())
