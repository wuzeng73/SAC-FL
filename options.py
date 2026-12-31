import argparse
import os
from Dataset.param_aug import ParamDiffAug


def args_parser():
    parser = argparse.ArgumentParser()
    path_dir = os.path.dirname(__file__)

    # Dataset paths (auto-download)
    parser.add_argument('--path_cifar10', type=str, default=os.path.join(path_dir, 'data/CIFAR10/'))
    parser.add_argument('--path_cifar100', type=str, default=os.path.join(path_dir, 'data/CIFAR100/'))
    parser.add_argument('--path_mnist', type=str, default=os.path.join(path_dir, 'data/MNIST/'))
    parser.add_argument('--path_svhn', type=str, default=os.path.join(path_dir, 'data/SVHN/'))

    # Basic parameters
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--num_clients', type=int, default=20)
    parser.add_argument('--num_online_clients', type=int, default=8)
    parser.add_argument('--num_rounds', type=int, default=200)
    parser.add_argument('--num_epochs_local_training', type=int, default=10)
    parser.add_argument('--batch_size_local_training', type=int, default=32)
    parser.add_argument('--match_epoch', type=int, default=100)
    parser.add_argument('--crt_epoch', type=int, default=300)
    parser.add_argument('--batch_real', type=int, default=32)
    parser.add_argument('--num_of_feature', type=int, default=100)
    parser.add_argument('--lr_feature', type=float, default=0.1)
    parser.add_argument('--lr_net', type=float, default=0.01)
    parser.add_argument('--batch_size_test', type=int, default=16)
    parser.add_argument('--lr_local_training', type=float, default=0.1)

    # Momentum and weight decay
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)


    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--non_iid_alpha', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--imb_type', default="exp", type=str)
    parser.add_argument('--imb_factor', default=0.01, type=float)
    parser.add_argument('--dis_metric', type=str, default='ours')
    parser.add_argument('--save_path', type=str, default=os.path.join(path_dir, 'result/'))
    parser.add_argument('--method', type=str, default='DSA')
    parser.add_argument('--dsa_strategy', type=str, default='color_crop_cutout_flip_scale_rotate')

    # Additional parameters
    parser.add_argument('--feat_beta', type=float, default=0.001)

    parser.add_argument('--scale', default=1, type=int)
    parser.add_argument('--teacher_arch', metavar='ARCH', default='resnet8')
    parser.add_argument('--dataset', type=str, default='cifar10', help='cifar10/cifar100/mnist/svhn')
    parser.add_argument('--beta', default=0.998, type=float)
    parser.add_argument('--result_save', type=str, default='results')
    parser.add_argument('--T', default=3.0, type=float)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--alpha', default=1, type=float)
    parser.add_argument('--center_alpha', default=0.0001, type=float)
    parser.add_argument('--match_alpha', default=0.0001, type=float)
    parser.add_argument('--clip_alpha', default=1.0, type=float)
    parser.add_argument('--small_match_epoch', type=int, default=3)
    parser.add_argument('--small_crt_epoch', type=int, default=3)
    parser.add_argument('--ins_temp', type=float, default=0.1)
    parser.add_argument('--contrast_alpha', default=0.0005, type=float)
    parser.add_argument('--pcl_start_fraction', type=float, default=0.3)
    parser.add_argument('--resume', default='', type=str)

    # CLIP filtering
    parser.add_argument('--clip_filter_thresh', type=float, default=0.17)

    # Federated optimization
    parser.add_argument('--mu', type=float, default=0.01)
    parser.add_argument('--init_belta', type=float, default=0.97)

    args = parser.parse_args()
    args.dsa_param = ParamDiffAug()
    args.dsa = True if args.method == 'DSA' else False

    return args