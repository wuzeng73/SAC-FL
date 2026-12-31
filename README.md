# SAC-FL

Semantic-Aware Calibration for Federated Learning with Long-Tailed Data

![SAC-FL framework](figures/architecture.png)

## Citation

W. Zeng, G. Mao, M. Li and L. Pan, "Semantic-Aware Calibration for Federated Learning with Long-Tailed Data," in IEEE Internet of Things Journal, doi: 10.1109/JIOT.2026.3769102.

## Training examples

```bash
# CIFAR-10-LT, IF=100 / IF=50 / IF=10
python main3.py --dataset cifar10 --num_classes 10 --imb_factor 0.01 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.19
python main3.py --dataset cifar10 --num_classes 10 --imb_factor 0.02 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.19
python main3.py --dataset cifar10 --num_classes 10 --imb_factor 0.1 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.19

# CIFAR-100-LT, IF=100 / IF=50 / IF=10
python main3.py --dataset cifar100 --num_classes 100 --imb_factor 0.01 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.17
python main3.py --dataset cifar100 --num_classes 100 --imb_factor 0.02 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.17
python main3.py --dataset cifar100 --num_classes 100 --imb_factor 0.1 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.17

# SVHN, IF=100 / IF=50 / IF=10
python main3.py --dataset svhn --num_classes 10 --imb_factor 0.01 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205
python main3.py --dataset svhn --num_classes 10 --imb_factor 0.02 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205
python main3.py --dataset svhn --num_classes 10 --imb_factor 0.1 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205

# MNIST, IF=100 / IF=50 / IF=10
python main3.py --dataset mnist --num_classes 10 --imb_factor 0.01 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205
python main3.py --dataset mnist --num_classes 10 --imb_factor 0.02 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205
python main3.py --dataset mnist --num_classes 10 --imb_factor 0.1 --num_rounds 200 --gpu 0 --clip_filter_thresh 0.205
```

## Acknowledgments

This code is developed based on the implementations of CLIP2FL and CReFF. We sincerely thank the authors of CLIP2FL and CReFF for making their code publicly available.

- J. Shi, S. Zheng, X. Yin, Y. Lu, Y. Xie, and Y. Qu, "CLIP-guided federated learning on heterogeneity and long-tailed data," in Proc. AAAI Conf. Artif. Intell. (AAAI), 2024, vol. 38, no. 13, pp. 14955–14963, doi: 10.1609/aaai.v38i13.29416.
- X. Shang, Y. Lu, G. Huang, and H. Wang, "Federated learning on heterogeneous and long-tailed data via classifier re-training with federated features," 2022, arXiv:2204.13399.
