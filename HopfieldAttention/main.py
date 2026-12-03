import os
import argparse
import torchvision.transforms as transforms
import torchvision
from Tools import *
from IMDB_utils import *
from Network import *
import sys

parser = argparse.ArgumentParser(description='Binary Equilibrium Propagation')
#hardware settings
parser.add_argument(
    '--device',
    type=int,
    default=0,
    help='GPU name to use cuda (default = -1 (no GPU) - other: 0, 1, ...')
#Architecture settings
parser.add_argument(
    '--archi',
    type=str,
    default='conv',
    help='Architecture to be trained: (default = "fc", other: "conv")')
parser.add_argument(
    '--layersList',
    nargs='+',
    type=int,
    default=[10],
    help='List of layer sizes (default: 10)')
parser.add_argument(
    '--convList',
    nargs='+',
    type=int,
    default=[64, 32, 1],
    help='List of channels for the convolution part (default = [64, 32, 10])')
parser.add_argument(
    '--padding',
    type=int,
    default=0,
    metavar='P',
    help='Padding (default: 0)')
parser.add_argument(
    '--kernelSize',
    type=int,
    default=5,
    metavar='KSize',
    help='Kernel size for convolution (default: 5)')
parser.add_argument(
    '--Fpool',
    type=int,
    default=2,
    metavar='Fp',
    help='Pooling filter size (default: 2)')
#EqProp settings
parser.add_argument(
    '--optimizer',
    type=str,
    default="sgd",
    help='Optimiser to use')
parser.add_argument(
    '--optim',
    type=str,
    default="ep",
    help='algo')
parser.add_argument(
    '--lr-decay',
    action='store_true',
    default=False,
    help='Learning rate scheduler to use')
parser.add_argument(
    '--activationFun',
    type=str,
    default="hardsigm",
    help='Activation function (default: hardsigm, others: sigm, tanh)')
parser.add_argument(
    '--T',
    type=int,
    default=150,
    metavar='T',
    help='Number of time steps in the free phase (default: 50)')
parser.add_argument(
    '--Kmax',
    type=int,
    default=10,
    metavar='Kmax',
    help='Number of time steps in the backward pass (default: 10)')
parser.add_argument(
    '--lambda_decay',
    type=float,
    default=5e-1,
    help='lambda to filter out pre-activations of neurons for relaxation')
parser.add_argument(
    '--beta',
    type=float,
    default=0.3,
    help='nudging parameter (default: 1)')
parser.add_argument(
    '--random_beta',
    type=int,
    default=1,
    help='Use random sign of beta for training or fixed >0 sign (default: 1, other: 0)')
#Binary optimization settings
parser.add_argument(
    '--third_phase',
    action='store_true',
    default=False,
    help='using a third phase to compute the gradients')
parser.add_argument(
    '--binary_settings',
    type=str,
    default='bin_W',
    help='Binary version of EP to use: binary weights only or binary weights + binary activation (default=bin_W, other: bin_W_N')
parser.add_argument(
    '--expand_output',
    type=int,
    default=1,
    help='Quantity by how much we enlarge the output layer (default=1)')
#Training settings
parser.add_argument(
    '--dataset',
    type=str,
    default='mnist',
    help='dataset used to train the network (default=mnist, other: cifar10')
parser.add_argument(
    '--lr',
    nargs='+',
    type=float,
    default=[0.025, 0.05, 0.1],
    help='learning rates for bias')
parser.add_argument(
    '--batchSize',
    type=int,
    default=64,
    help='Batch size (default=10)')
parser.add_argument(
    '--test_batchSize',
    type=int,
    default=512,
    help='Testing B0atch size (default=512)')
parser.add_argument(
    '--epochs',
    type=int,
    default=2,
    metavar='N',
help='number of epochs to train (default: 1)')
parser.add_argument(
    '--seq_len',
    type=int,
    default=128,
    help='Sequence length in the forward pass (default: 300)')
parser.add_argument(
    '--ts_decay',
    type=float,
    default=0.1,
    help='decay factor for each timesteps')
args = parser.parse_args()


if args.archi == "fc":    
    if args.dataset == 'mnist':
        transforms=[torchvision.transforms.ToTensor(),ReshapeTransform((-1,))]
        
        train_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(root='../data', train=True, download=True,
                                transform=torchvision.transforms.Compose(transforms),
                                target_transform=ReshapeTransformTarget(10, args.expand_output)),
        batch_size = args.batchSize, shuffle=True)
        
        test_loader = torch.utils.data.DataLoader(
        torchvision.datasets.MNIST(root='../data', train=False, download=True,
                                transform=torchvision.transforms.Compose(transforms),
                                target_transform=ReshapeTransformTarget(10, args.expand_output)),
        batch_size = args.test_batchSize, shuffle=True)
    elif args.dataset == 'dvsgesture':
        train_loader, test_loader = load_dataset_dvsgesture(args)
    
elif args.archi == "conv":
    if args.dataset == 'mnist':
        transforms=[transforms.ToTensor()]
    
        train_loader = torch.utils.data.DataLoader(torchvision.datasets.MNIST(root='../data', train=True, download=True,
                            transform=torchvision.transforms.Compose(transforms),
                            target_transform=ReshapeTransformTarget(10, args.expand_output)),
                            batch_size = args.batchSize, shuffle=True)
    
        test_loader = torch.utils.data.DataLoader(torchvision.datasets.MNIST(root='../data', train=False, download=True,
                            transform=torchvision.transforms.Compose(transforms),
                            target_transform=ReshapeTransformTarget(10, args.expand_output)),
                            batch_size = args.test_batchSize, shuffle=True)
    
    elif args.dataset == 'cifar10':
        scale = False
        train_transforms=[transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomCrop(size=[32,32], padding = 4, padding_mode='edge'),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))]
        test_transforms=[transforms.ToTensor(),
                    transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))]
        if scale:
            transform_train = torchvision.transforms.Compose([torchvision.transforms.RandomHorizontalFlip(0.5),
                                                          torchvision.transforms.RandomCrop(size=[32,32], padding=4, padding_mode='edge'),
                                                          torchvision.transforms.ToTensor(), 
                                                          torchvision.transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), 
                                                                                           std=(3*0.2023, 3*0.1994, 3*0.2010)) ])

            transform_test = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), 
                                                            torchvision.transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), 
                                                                                            std=(3*0.2023, 3*0.1994, 3*0.2010)) ]) 
    
        train_loader = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='../data', train=True, download=True,
                            transform=torchvision.transforms.Compose(train_transforms),
                            target_transform=ReshapeTransformTarget(10, args.expand_output)),
                            batch_size = args.batchSize, shuffle=True)
    
        test_loader = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='../data', train=False, download=True,
                            transform=torchvision.transforms.Compose(test_transforms),
                            target_transform=ReshapeTransformTarget(10, args.expand_output)),
                            batch_size = args.test_batchSize, shuffle=True)
    elif args.dataset == 'dvsgesture':
        train_loader, test_loader = load_dataset_dvsgesture(args)
elif args.archi == "att":
    if args.dataset == 'imdb':
        train_loader, test_loader = get_imdb_loaders(args, cache_dir=os.path.join("data", f"imdb_cache_seq{args.seq_len}"))

    else:
        raise NotImplementedError('Dataset not implemented')
if args.activationFun == 'hardsigm':
    def rho(x):
        # return (1 + F.hardtanh(x - 1)) * 0.5
        return x.clamp(min = 0).clamp(max = 1)
    def rhop(x):
        # inside = torch.logical_and((x - 1.0) > -1.0, (x - 1.0) < 1.0)  # bool
        # return inside.to(x.dtype) * 0.5
        return (x >= 0) & (x <= 1)
elif args.activationFun == 'hardtanh':
    def rho(x):
        return x.clamp(min = -1).clamp(max = 1)
    def rhop(x):
        return (x >= -1) & (x <= 1)
elif args.activationFun == 'heaviside':
    def rho(x):
        return (((torch.sign(x)+1)/2)*(x != 0).float() + (x == 0).float()).float()
    def rhop(x):
        return ((x >= -0.5) & (x <= 0.5)).float()


if __name__ == '__main__':
    args.layersList.reverse()
        
    command_line = ' '.join(sys.argv)

    print('\n')
    print(command_line)
    print('\n')
    if os.name != 'posix':
        prefix = '\\'
    else:
        prefix = '/'

    #'''Train a fully-connected architecture - binary and full-precision or binary activation '''
    def should_no_decay(name):
        nd_keys = [
            ".bias", "bn", "gn", "ln", "norm",      # norms/biases
            "beta", "tau", "v_th", "threshold",     # neuron dynamics
            "refrac", "alpha", "t_const", "dt",     # more dynamics
            "mem", "state", "running"               # state-like params
        ]
        lname = name.lower()
        return any(k in lname for k in nd_keys)
    best = -1
    best_train = 0 
    if args.archi == 'fc':
        
        if args.binary_settings == 'bin_W_N':
            net = Network_fc_bin_W_N(args)
        elif args.binary_settings == 'bin_crn':
            net = Network_fc_CRN(args)
    elif args.archi == 'conv':
        if args.binary_settings == 'bin_W_N':
            net = Network_conv_bin_W_N(args)       
        elif args.binary_settings == 'bin_crn':
            net = Network_conv_CRN(args)
    elif args.archi == 'att':
        net = Network_Attention_CRN(args)
    if net.cuda:
        net.to(net.device)

    optim_params = []

    
    if args.optimizer=='adamw':

        if hasattr(net, 'W'):
            for idx, (n, p) in enumerate(net.W.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2], "weight_decay": 0.0}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2], "weight_decay": 1e-2}  )
        else:
            for idx, (n, p) in enumerate(net.conv.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2], "weight_decay": 0.0}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2], "weight_decay": 1e-4}  )
            for idx, (n, p) in enumerate(net.fc.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2 + len(net.conv)], "weight_decay": 0.0}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2 + len(net.conv)], "weight_decay": 1e-4}  )
        
        optimizer = torch.optim.AdamW(optim_params, maximize=True, betas=(0.9, 0.999), eps=1e-8)
    else:
        if hasattr(net, 'W'):
            for idx, (n, p) in enumerate(net.W.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2]}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2]}  )
        else:
            for idx, (n, p) in enumerate(net.conv.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2]}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2]}  )
            for idx, (n, p) in enumerate(net.fc.named_parameters()):
                if not p.requires_grad: 
                    continue
                if should_no_decay(n):
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2 + len(net.conv)]}  )
                else:
                    optim_params.append(  {'params': p, 'lr': args.lr[idx//2 + len(net.conv)]}  )
        if args.optimizer=='sgd':
            optimizer = torch.optim.SGD(optim_params, momentum=0.9, maximize=True, weight_decay=3e-4)
        elif args.optimizer=='adam':
            optimizer = torch.optim.Adam(optim_params, maximize=True, weight_decay = 1e-4)
        else:
            optimizer = torch.optim.SGD(optim_params, momentum=0, maximize=True)

    # Constructing the scheduler
    if args.lr_decay:
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-7)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                            T_max=(300 if args.archi=='att' else args.epochs), # Number of epochs for cosine decay
                                            eta_min=0.0
                                        )
        # warmup_epochs = 5
        # warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,
        #                             start_factor=0.01,  # Start at 1% of base_lr
        #                             end_factor=1.0,     # End at 100% of base_lr
        #                             total_iters=warmup_epochs # Number of epochs for warmup
        #                         )
        # main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
        #                                     T_max=(args.epochs - warmup_epochs), # Number of epochs for cosine decay
        #                                     eta_min=0.0
        #                                 )
        # scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
        #                         schedulers=[warmup_scheduler, main_scheduler],
        #                         milestones=[warmup_epochs] # The epoch to switch schedulers
        #                     )
    else:
        scheduler = None


    if args.archi == 'fc' or args.archi == 'att':
        for epoch in range(args.epochs):
            net.epoch = epoch
            ave_train_error, single_train_error, train_loss, nb_changes_epoch = train_fc(net, args, train_loader, epoch, optimizer, optim=args.optim)
            ave_test_error, single_test_error, test_loss = test_fc(net, args, test_loader)
    
            print(f'Epoch {epoch} Summary')
            print(f'train error: {single_train_error}; test error: {single_test_error}')
            print(f'train_loss: {train_loss}; test loss: {test_loss}')
            if scheduler is not None:
                scheduler.step()
            if best < 100 - single_test_error:
                best = 100 - single_test_error
                best_train = 100 - single_train_error
        
         
    #'''Train a convolutionnal architecture - binary and full-precision or binary activation '''
    elif args.archi == 'conv':

        for epoch in range(args.epochs):
            # TODO
            # if epoch == 50: break
            net.epoch = epoch+1
            # lr = cosine_lr_step(epoch, args.epochs, args.lr, warmup_steps=2, min_lr=1e-7)
            ave_train_error, single_train_error, train_loss, nb_changes_epoch_fc, nb_changes_epoch_conv = train_conv(net, args, train_loader, epoch, optimizer, optim=args.optim, ts_decay=args.ts_decay)
            ave_test_error, single_test_error, test_loss = test_conv(net, args, test_loader, optim=args.optim, ts_decay=args.ts_decay)
            
            print(f'Epoch {epoch} Summary')
            print(f'train error: {single_train_error}; test error: {single_test_error}')
            print(f'train_loss: {train_loss}; test loss: {test_loss}')

            if scheduler is not None:
                scheduler.step()
            if best < 100 - single_test_error:
                best = 100 - single_test_error
                best_train = 100 - single_train_error
    print(f'Best Performance Train Accuracy {best_train}, Test Accuracy {best}')
