import torch
import torch.nn as nn
from scipy import*
from copy import*
from tqdm import tqdm

import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision

#================= FC ARCHITECTURES ===================================================
def train_fc(net, args, train_loader, epoch, optimizer, optim='ep'):
    print(optim)
    net.train()
    criterion = nn.MSELoss(reduction = 'sum')
    ave_falsePred, single_falsePred, loss_loc = 0, 0, 0
    nb_changes = [0. for k in range(len(args.layersList)-1)]
    
    if (optim == 'bptt'):
        for i in range(len(net.W)):
            net.W[i].weight.requires_grad = True
            if net.W[i].bias is not None:
                net.W[i].bias.requires_grad = True
    for batch_idx, (data, targets) in enumerate(tqdm(train_loader)):
        if True:
            if (optim == 'bptt'):
                net.zero_grad()
            
            if args.random_beta == 1 and not args.third_phase:
                net.beta = torch.sign(torch.randn(1)) * args.beta
                
            s = net.initHidden(args, data)

            if net.cuda:
                targets = targets.to(net.device)
                net.beta = net.beta.to(net.device)
                for i in range(len(s)):
                    s[i] = s[i].to(net.device)

            #free phase
            s = net.forward(args, s, optim = optim)
            seq = [x.detach().clone() for x in s]
            
            #loss
            loss = (1/(2*s[0].size(0)))*criterion(s[0], targets) # loss for the mini-batch
            loss_loc += loss                                   # cumulative loss for the epoch

            #nudged phase
            if (optim == 'ep'):
                s = net.forward(args, s, target = targets, beta = net.beta, optim = optim)
                if args.third_phase:
                    s_pos = [x.detach().clone() for x in s]
                    # s_pos = s.copy()
                    s_neg = net.forward(args, seq, target = targets, beta = -net.beta)
                    #update and track the weghts of the network
                    net.updateWeight(s_pos, s_neg, args, beta=net.beta*2)
                else:
                    #update and track the weights of the network (s-seq)
                    net.updateWeight(s, seq, args, beta=net.beta)
            elif (optim == 'bptt'):
                loss.backward()

            optimizer.step()
            
            #compute averaged error over the sub-classes
            pred_ave = torch.stack([item.sum(1) for item in seq[0].split(args.expand_output, dim = 1)], 1) /args.expand_output
            targets_red = torch.stack([item.sum(1) for item in targets.split(args.expand_output, dim = 1)], 1) /args.expand_output
            ave_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred_ave, dim = 1)).int().sum(dim=0)
            
            #compute error computed on the first neuron of each sub class
            pred_single = torch.stack([item[:,0] for item in seq[0].split(args.expand_output, dim = 1)], 1)
            single_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred_single, dim = 1)).int().sum(dim=0)

    ave_train_error = (ave_falsePred.float() / float(len(train_loader.dataset))) * 100
    single_train_error = (single_falsePred.float() / float(len(train_loader.dataset))) * 100
        
    total_loss = loss_loc/ len(train_loader.dataset)
    return ave_train_error, single_train_error, total_loss, nb_changes


def test_fc(net, args, test_loader):

    net.eval()
    criterion = nn.MSELoss(reduction = 'sum')
    ave_falsePred, single_falsePred, loss_loc = 0, 0, 0

    if args.dataset == 'dvsgesture':
        onehot = ReshapeTransformTargetDVS(args.num_classes, args.expand_output)
    for batch_idx, (data, targets) in enumerate(test_loader):
        if args.dataset == 'dvsgesture':
            pred = []
            targets = onehot(targets).float().to(net.device)
            for t in range(data.shape[0]):
                cur_data = data[t]
                cur_data = cur_data.reshape(cur_data.size(0), -1)
                s = net.initHidden(args, cur_data)
                if net.cuda:
                    targets = targets.to(net.device)
                    for i in range(len(s)):
                        s[i] = s[i].to(net.device)

                #free phase
                s = net.forward(args, s)

                #loss
                loss = (1/(2*s[0].size(0)))*criterion(s[0], targets)
                loss_loc += loss

                # compute error
                # compute averaged error over the sub-classes
                pred_ave = torch.stack([item.sum(1) for item in s[0].split(args.expand_output, dim = 1)], 1)/args.expand_output
                pred.append(pred_ave)
            
            pred = torch.stack(pred, dim=0).sum(0)
            
            targets_red = torch.stack([item.sum(1) for item in targets.split(args.expand_output, dim = 1)], 1)/args.expand_output
            ave_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred, dim = 1)).int().sum(dim=0)
            #compute error computed on the first neuron of each sub class
            pred_single = torch.stack([item[:,0] for item in s[0].split(args.expand_output, dim = 1)], 1)
            single_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred_single, dim = 1)).int().sum(dim=0)
        else:
            s = net.initHidden(args, data)
            if net.cuda:
                targets = targets.to(net.device)
                for i in range(len(s)):
                    s[i] = s[i].to(net.device)

            #free phase
            s = net.forward(args, s)

            #loss
            loss_loc += (1/(2*s[0].size(0)))*criterion(s[0], targets)

            #compute averaged error over the sub_classses
            pred_ave = torch.stack([item.sum(1) for item in s[0].split(args.expand_output, dim = 1)], 1)/args.expand_output
            targets_red = torch.stack([item.sum(1) for item in targets.split(args.expand_output, dim = 1)], 1)/args.expand_output
            ave_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred_ave, dim = 1)).int().sum(dim=0)

            #compute error computed on the first neuron of each sub class
            pred_single = torch.stack([item[:,0] for item in s[0].split(args.expand_output, dim = 1)], 1)
            single_falsePred += (torch.argmax(targets_red, dim = 1) != torch.argmax(pred_single, dim = 1)).int().sum(dim=0)

    ave_test_error = (ave_falsePred.float() / float(len(test_loader.dataset))) * 100
    single_test_error = (single_falsePred.float() / float(len(test_loader.dataset))) * 100
        
    test_loss = loss_loc/ len(test_loader.dataset)

    return ave_test_error, single_test_error, test_loss


#================= CONV ARCHITECTURES ===================================================
def train_conv(net, args, train_loader, epoch, optimizer, optim = 'ep', ts_decay=0.1):
    pass
    


def test_conv(net, args, test_loader, optim = 'ep', ts_decay=0.1):
    pass
    
#=======================================================================================================
#=========================================== COMMONS ===================================================
#=======================================================================================================


def load_dataset_dvsgesture(args):
    try:
        import tonic
        from tonic import DiskCachedDataset
        import tonic.transforms as tonictransforms
    except ImportError as exc:
        raise ImportError("DVS Gesture requires tonic; install it with pip install tonic==1.6.0") from exc
    # sensor_size = tonic.datasets.DVSGesture.sensor_size -- the default for DVSGesture Dataset is (128, 128, 2)
    sensor_size = (32, 32, 2)
    ts = 60
    if args.archi == 'fc':
        train_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                            tonictransforms.Downsample(spatial_factor=0.25),
                                            #   tonictransforms.DropEvent(p=0.05),       
                                            tonictransforms.ToFrame(sensor_size=sensor_size,
                                                                n_time_bins=ts),
                                            ReshapeTransform((ts,-1)),
                                            ])

        test_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                            tonictransforms.Downsample(spatial_factor=0.25),
                                            tonictransforms.ToFrame(sensor_size=sensor_size,
                                                                n_time_bins=ts),
                                            ReshapeTransform((ts,-1)),
                                            ])
    else:
        train_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                            tonictransforms.Downsample(spatial_factor=0.25),
                                            #   tonictransforms.DropEvent(p=0.05),       
                                            tonictransforms.ToFrame(sensor_size=sensor_size,
                                                                n_time_bins=ts),
                                            ])

        test_transform = transforms.Compose([tonictransforms.Denoise(filter_time=10000),
                                            tonictransforms.Downsample(spatial_factor=0.25),
                                            tonictransforms.ToFrame(sensor_size=sensor_size,
                                                                n_time_bins=ts),
                                            ])

    trainset = tonic.datasets.DVSGesture('./data', transform=train_transform, train=True)
    testset = tonic.datasets.DVSGesture('./data', transform=test_transform, train=False)
    cached_trainset = DiskCachedDataset(trainset, cache_path=f'./data/cache/dvs/train_ts{ts}')
    cached_testset = DiskCachedDataset(testset, cache_path=f'./data/cache/dvs/test_ts{ts}')

    train_loader = DataLoader(cached_trainset, batch_size=args.batchSize, collate_fn=tonic.collation.PadTensors(batch_first=False), shuffle=True)
    test_loader = DataLoader(cached_testset, batch_size=args.test_batchSize, collate_fn=tonic.collation.PadTensors(batch_first=False))

    args.input_size     = 64
    args.input_channels = 2
    args.num_classes = 11
    return train_loader, test_loader


    
class ReshapeTransformTargetDVS:
    def __init__(self, number_classes, expand_output):
        self.number_classes = number_classes
        self.expand_output = expand_output

    def __call__(self, target):
        target_onehot = torch.nn.functional.one_hot(target.long(), self.number_classes)
        res = target_onehot.repeat_interleave(self.expand_output).reshape(target.shape[0], -1)
        return res
    
class ReshapeTransform:
    def __init__(self, new_size):
        self.new_size = new_size

    def __call__(self, img):
        if type(img) != torch.Tensor:
            img = torch.tensor(img)
        return torch.reshape(img, self.new_size)


class ReshapeTransformTarget:
    def __init__(self, number_classes, expand_output):
        self.number_classes = number_classes
        self.expand_output = expand_output

    def __call__(self, target):
        target=torch.tensor(target).unsqueeze(0).unsqueeze(1)
        target_onehot = torch.zeros((1,self.number_classes))
        return target_onehot.scatter_(1, target, 1).repeat_interleave(self.expand_output).squeeze(0)