# Rethinking Cross-Modal Retrieval with Real-World Annotations

Before training, you need to download the datasets (https://pan.baidu.com/s/1AhYocu3HO0kb0hZXY5goyA?pwd=ARCL). You can either download the pre-generated noisy partial label files (https://pan.baidu.com/s/1AhYocu3HO0kb0hZXY5goyA?pwd=ARCL) or generate them yourself:

```
python ./ARCL/utils/generate_noisy_partial_label.py
```

Train on a single dataset:

```
python ./ARCL/main.py --datasets inria --partial_rates 0.02 --noise_rates 0.2 --log_name arcl
```

Run batch experiments across multiple datasets and label settings:

```
python ./ARCL/main.py --datasets inria xmedianet2views --partial_rates 0.02 0.03 0.04 --noise_rates 0.2 0.3 0.4 --log_name arcl
```
