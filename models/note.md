seed123:
- seed: as name suggest
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: 0.181
- accuracy: 97.36% Test 16/3748, 97.53% Train 16/3748

next test: change to linear at f10, see if embedding look better

LinearAtF10:
- seed: as name suggest
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.07 ish i guess
- accuracy: 97% (within noise to seed123)

seed123_64bit
- seed: seed123
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.093
- accuracy: 97.68% Test 16/2000, 97.36% Train 16/3500

tanh_model
- seed: tanh_model
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.168
- accuracy: 97.44% Test 16/3748, 97.95% Train 16/3748
- tanh at f10

softsign_model
- seed: same as name
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.183
- accuracy: 97.29% Test 16/3748, 97.67% Train 16/3748
- tanh at f10

L2_normalized_model
- seed: same as name
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.183
- accuracy: 97.29% Test 16/3748, 97.67% Train 16/3748
- F.normalize at f10

SiLU_model
- seed: same as name
- dtype: float32
- batch_size: 16
- epoch: 16
- optimizer: adam
- lr: 1e-3
- last train loss: ~0.160
- accuracy: 97.65% Test 16/3748, 97.69% Train 16/3748
- F.SiLU at f10