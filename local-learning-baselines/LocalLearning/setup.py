# -*- coding: utf-8 -*-

"""
------------------------------------------------------------------------------

Copyright (C) 2019 Université catholique de Louvain (UCLouvain), Belgium.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

------------------------------------------------------------------------------

 "setup.py" - Setup configuration and dataset loading.
 
 Project: DRTP - Direct Random Target Projection

 Authors:  C. Frenkel and M. Lefebvre, Université catholique de Louvain (UCLouvain), 09/2019

 Cite/paper: C. Frenkel, M. Lefebvre and D. Bol, "Learning without feedback:
             Fixed random learning signals allow for feedforward training of deep neural networks,"
             Frontiers in Neuroscience, vol. 15, no. 629892, 2021. doi: 10.3389/fnins.2021.629892

------------------------------------------------------------------------------
"""


import torch
import torchvision
import tonic
import tonic.transforms as tonictransforms  # Not to be mistaken with torchdata.transfroms
from tonic import DiskCachedDataset
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms,datasets
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
import numpy as np
import os
import sys
import subprocess
import math
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def setup(args):
    args.cuda = not args.cpu and torch.cuda.is_available()
    if args.cuda:
        print("=== The available CUDA GPU will be used for computations.")
        # memory_load = get_gpu_memory_usage()
        # cuda_device = np.argmin(memory_load).item()
        # torch.cuda.set_device(cuda_device)
        # device = torch.cuda.current_device()
        device = 'cuda'
    else:
        device = torch.device('cpu')
    
    kwargs = {'num_workers': 2, 'pin_memory': True} if args.cuda else {}
    if args.dataset == "regression_synth":
        print("=== Loading the synthetic regression dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_regression_synth(args, kwargs)
    elif args.dataset == "classification_synth":
        print("=== Loading the synthetic classification dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_classification_synth(args, kwargs)
    elif args.dataset == "MNIST":
        print("=== Loading the MNIST dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_mnist(args, kwargs)
    elif args.dataset == "CIFAR10":
        print("=== Loading the CIFAR-10 dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_cifar10(args, kwargs)
    elif args.dataset == "CIFAR10aug":
        print("=== Loading and augmenting the CIFAR-10 dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_cifar10_augmented(args, kwargs)
    elif args.dataset == "CIFAR10DVS":
        print("=== Loading and augmenting the CIFAR-10 DVS dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_cifar10_dvs(args, kwargs)
    elif args.dataset == "DVSGesture":
        print("=== Loading and augmenting the DVS Gesture dataset...")
        (train_loader, traintest_loader, test_loader) = load_dataset_dvsgesture(args, kwargs)
    else:
        print("=== ERROR - Unsupported dataset ===")
        sys.exit(1)
    args.regression = (args.dataset == "regression_synth")

    return (device, train_loader, traintest_loader, test_loader)

def get_gpu_memory_usage():
    if sys.platform == "win32":
        curr_dir = os.getcwd()
        nvsmi_dir = r"C:\Program Files\NVIDIA Corporation\NVSMI"
        os.chdir(nvsmi_dir)
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used','--format=csv,nounits,noheader'])
        os.chdir(curr_dir)
    else:
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used','--format=csv,nounits,noheader'])
    gpu_memory = [int(x) for x in result.decode('utf-8').strip().split('\n')]
    return gpu_memory

def load_dataset_regression_synth(args, kwargs):

    trainset = SynthDataset("regression","train")
    testset  = SynthDataset("regression", "test")

    if args.attack == 'backdoor':
        trainset = PoisonedDataset(trainset, args.source_label, args.target_label, proportion=args.proportion)
        testpoison = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=1)
        testclean = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=0)
    else:
        testpoison = testset
        testclean = testset
    train_loader     = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,      shuffle=True , **kwargs)
    traintest_loader = torch.utils.data.DataLoader(testpoison, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    test_loader      = torch.utils.data.DataLoader(testclean , batch_size=args.test_batch_size, shuffle=False, **kwargs)
    
    args.input_size     = trainset.input_size
    args.input_channels = trainset.input_channels
    args.label_features = trainset.label_features
    
    return (train_loader, traintest_loader, test_loader)

def load_dataset_classification_synth(args, kwargs):

    trainset = SynthDataset("classification","train")
    testset  = SynthDataset("classification", "test")
    if args.attack == 'backdoor':
        trainset = PoisonedDataset(trainset, args.source_label, args.target_label, proportion=args.proportion)
        testpoison = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=1)
        testclean = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=0)
    else:
        testpoison = testset
        testclean = testset
    train_loader     = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,      shuffle=True , **kwargs)
    traintest_loader = torch.utils.data.DataLoader(testpoison, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    test_loader      = torch.utils.data.DataLoader(testclean , batch_size=args.test_batch_size, shuffle=False, **kwargs)

    args.input_size     = trainset.input_size
    args.input_channels = trainset.input_channels
    args.label_features = trainset.label_features
    
    return (train_loader, traintest_loader, test_loader)

def load_dataset_mnist(args, kwargs):
    transform_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.0,),(1.0,))])
    trainset     = datasets.MNIST('./DATASETS', train=True,  download=True, transform=transform_mnist)
    testset      = datasets.MNIST('./DATASETS', train=False, download=True, transform=transform_mnist)
    if args.attack == 'backdoor':
        trainset = PoisonedDataset(trainset, args.source_label, args.target_label, proportion=args.proportion, transform=transform_mnist)
        testpoison = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=1, transform=transform_mnist)
        testclean = PoisonedDataset(testset,  args.source_label, args.target_label, proportion=0, transform=transform_mnist)
    else:
        testpoison = testset
        testclean = testset
    train_loader     = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,      shuffle=True , **kwargs)
    traintest_loader = torch.utils.data.DataLoader(testpoison, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    test_loader      = torch.utils.data.DataLoader(testclean , batch_size=args.test_batch_size, shuffle=False, **kwargs)
   
    args.input_size     = 28
    args.input_channels = 1
    args.label_features = 10

    return (train_loader, traintest_loader, test_loader)

def load_dataset_cifar10(args, kwargs):
    normalize = transforms.Normalize(mean=[x/255.0 for x in [125.3, 123.0, 113.9]], std=[x/255.0 for x in [63.0, 62.1, 66.7]])
    transform_cifar10 = transforms.Compose([transforms.ToTensor(),normalize,])
    
    trainset     = datasets.CIFAR10('./DATASETS', train=True,  download=True, transform=transform_cifar10)
    testset      = datasets.CIFAR10('./DATASETS', train=False, download=True, transform=transform_cifar10)
    train_loader     = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,      shuffle=True , **kwargs)
    traintest_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    test_loader      = torch.utils.data.DataLoader(testset , batch_size=args.test_batch_size, shuffle=False, **kwargs)

    args.input_size     = 32
    args.input_channels = 3
    args.label_features = 10

    return (train_loader, traintest_loader, test_loader)

def load_dataset_cifar10_augmented(args, kwargs):
    #Source: https://zhenye-na.github.io/2018/09/28/pytorch-cnn-cifar10.html
    
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[x/255.0 for x in [125.3, 123.0, 113.9]],
                             std=[x/255.0 for x in [63.0, 62.1, 66.7]]),
    ])
    
    # Normalize the test set same as training set without augmentation
    transform_test = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize(mean=[x/255.0 for x in [125.3, 123.0, 113.9]], std=[x/255.0 for x in [63.0, 62.1, 66.7]]),
    ])
    
    trainset     = datasets.CIFAR10('./DATASETS', train=True,  download=True, transform=transform_train)
    testset      = datasets.CIFAR10('./DATASETS', train=False, download=True, transform=transform_test)
    train_loader     = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,      shuffle=True , **kwargs)
    traintest_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
    test_loader      = torch.utils.data.DataLoader(testset , batch_size=args.test_batch_size, shuffle=False, **kwargs)
    
    args.input_size     = 32
    args.input_channels = 3
    args.label_features = 10

    return (train_loader, traintest_loader, test_loader)

def load_dataset_dvsgesture(args, kwargs):
    batch_size = args.batch_size
    # sensor_size = tonic.datasets.DVSGesture.sensor_size -- the default for DVSGesture Dataset is (128, 128, 2)
    sensor_size = (32, 32, 2)
    

    train_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                          tonictransforms.Downsample(spatial_factor=0.25),
                                          tonictransforms.ToFrame(sensor_size=sensor_size,
                                                             n_time_bins=args.time_steps),
                                          ])

    test_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                        tonictransforms.Downsample(spatial_factor=0.25),
                                        tonictransforms.ToFrame(sensor_size=sensor_size,
                                                            n_time_bins=args.time_steps ),
                                        ])

    trainset = tonic.datasets.DVSGesture('./DATASETS', transform=train_transform, train=True)
    testset = tonic.datasets.DVSGesture('./DATASETS', transform=test_transform, train=False)

    cached_trainset = DiskCachedDataset(trainset, cache_path=f'./DATASETS/cache/dvs/train_ts{args.time_steps}')
    cached_testset = DiskCachedDataset(testset, cache_path=f'./DATASETS/cache/dvs/test_ts{args.time_steps}')

    train_loader = DataLoader(cached_trainset, batch_size=batch_size, collate_fn=tonic.collation.PadTensors(batch_first=False), shuffle=True)
    test_loader = DataLoader(cached_testset, batch_size=batch_size, collate_fn=tonic.collation.PadTensors(batch_first=False))
    traintest_loader  = None

    args.input_size     = 32
    args.input_channels = 2
    args.label_features = 11
    return (train_loader, traintest_loader, test_loader)

def split_to_train_test_set(train_ratio: float, origin_dataset: torch.utils.data.Dataset, num_classes: int, random_split: bool = True):
    '''
    :param train_ratio: split the ratio of the origin dataset as the train set
    :type train_ratio: float
    :param origin_dataset: the origin dataset
    :type origin_dataset: torch.utils.data.Dataset
    :param num_classes: total classes number, e.g., ``10`` for the MNIST dataset
    :type num_classes: int
    :param random_split: If ``False``, the front ratio of samples in each classes will
            be included in train set, while the reset will be included in test set.
            If ``True``, this function will split samples in each classes randomly. The randomness is controlled by
            ``numpy.randon.seed``
    :type random_split: int
    :return: a tuple ``(train_set, test_set)``
    :rtype: tuple
    '''
    label_idx = []
    for i in range(num_classes):
        label_idx.append([])

    for i, item in enumerate(origin_dataset):
        y = item[1]
        if isinstance(y, np.ndarray) or isinstance(y, torch.Tensor):
            y = y.item()
        label_idx[y].append(i)
    train_idx = []
    test_idx = []
    if random_split:
        for i in range(num_classes):
            np.random.shuffle(label_idx[i])

    for i in range(num_classes):
        pos = math.ceil(label_idx[i].__len__() * train_ratio)
        train_idx.extend(label_idx[i][0: pos])
        test_idx.extend(label_idx[i][pos: label_idx[i].__len__()])

    return torch.utils.data.Subset(origin_dataset, train_idx), torch.utils.data.Subset(origin_dataset, test_idx)
        
def load_dataset_cifar10_dvs(args, kwargs):
    NUM_WORKERS = 8
    IMG_SIZE   = 48
    BASE_SENSOR = getattr(tonic.datasets.CIFAR10DVS, "sensor_size", (128, 128, 2))
    event_transform = tonictransforms.Compose([
        tonictransforms.Denoise(filter_time=args.time_steps),                           # remove isolated noise events
        tonictransforms.Downsample(sensor_size=BASE_SENSOR, target_size=(IMG_SIZE, IMG_SIZE)),
    ])
    
    to_frames = tonictransforms.ToFrame(sensor_size=(IMG_SIZE, IMG_SIZE, 2), n_time_bins=args.time_steps)
    # test_transform = transforms.Compose([tonictransforms.Denoise(filter_time=args.time_steps),
    #                                     tonictransforms.Downsample(spatial_factor=0.25),
    #                                     tonictransforms.ToFrame(sensor_size=sensor_size,
    #                                                         n_time_bins=args.time_steps ),
    #                                     ])

    def events_to_tensor(events):
        frames = to_frames(events)                  # numpy, typically (T, H, W, C)
        x = torch.from_numpy(frames).float()
        # if x.ndim == 4 and x.shape[-1] in (1, 2):   # ensure (T, C, H, W)
        #     x = x.permute(0, 3, 1, 2)
        # # per-sample magnitude normalization
        # x = x / (x.abs().mean() + 1e-6)
        return x
    full_ds = tonic.datasets.CIFAR10DVS(
        save_to='./DATASETS',
        transform=tonictransforms.Compose([event_transform, events_to_tensor])
    )
    # (Optional) cache transformed samples to disk to speed up later epochs
    full_ds = DiskCachedDataset(full_ds, cache_path=os.path.join('./DATASETS', f"cifar10dvs_{args.time_steps}"))
    n_total = len(full_ds)
    n_val   = int(round(0.1 * n_total))
    n_train = n_total - n_val
    g = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=g)

   
    # 5) DataLoaders
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.test_batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0)
    )
    from collections import Counter

    def count_from_loader(loader):
        c = Counter()
        for _, labels in loader:
            c.update(labels.detach().cpu().tolist())
        return c
    args.input_size     = IMG_SIZE
    args.input_channels = 2
    args.label_features = 10


    return train_loader, val_loader, val_loader
