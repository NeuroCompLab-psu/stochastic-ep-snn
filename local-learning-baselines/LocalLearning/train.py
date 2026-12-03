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

 "train.py" - Initializing the network, optimizer and loss for training and testing.
 
 Project: DRTP - Direct Random Target Projection

 Authors:  C. Frenkel and M. Lefebvre, Université catholique de Louvain (UCLouvain), 09/2019

 Cite/paper: C. Frenkel, M. Lefebvre and D. Bol, "Learning without feedback:
             Fixed random learning signals allow for feedforward training of deep neural networks,"
             Frontiers in Neuroscience, vol. 15, no. 629892, 2021. doi: 10.3389/fnins.2021.629892

------------------------------------------------------------------------------
"""
import gc
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
from torchvision import transforms
import models
from copy import deepcopy
import random
import numpy as np
from tqdm import tqdm
def topk_correct(logits: torch.Tensor, targets: torch.Tensor, topk=(1,5)):
    """
    Returns the number of correct predictions for each k in topk.
    logits: [B, C] or [B, T, C]
    targets: [B] (class indices)
    """
    if logits.dim() == 3:           # [B, T, C] -> reduce time (mean logits)
        logits = logits.mean(dim=1) # or .sum(dim=1) if you prefer

    maxk = max(topk)
    _, pred = logits.topk(maxk, dim=1)        # [B, maxk] class indices
    pred = pred.t()                           # [maxk, B]
    correct = pred.eq(targets.view(1, -1))    # [maxk, B] boolean

    return [correct[:k].reshape(-1).sum().item() for k in topk]  # counts

def train(args, device, train_loader, traintest_loader, test_loader):
    for trial in range(1,args.trials+1):
        # Network topology
        model = models.NetworkBuilder(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                      label_features=args.label_features, train_batch_size=args.batch_size, 
                                      train_mode=args.train_mode, dropout=args.dropout, conv_act=args.conv_act, 
                                      hidden_act=args.hidden_act, output_act=args.output_act, 
                                      fc_zero_init=args.fc_zero_init, act_args={'beta':args.beta, 'thr':args.thr},
                                      loss=args.loss, use_mem=args.use_mem, fisher=args.fisher, device=device)
                                      
        model = torch.nn.DataParallel(model)
        model.cuda()
        dual = None
        if args.pretrained:
            model.load_state_dict(torch.load(args.pretrained))
            
            model.load_state_dict(torch.load(args.pretrained))
            dual = create_conversion_model(args, device)
        if args.cuda:
            model.cuda()
        if args.optimizer == 'SGD':
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=3e-4, nesterov=False)
        elif args.optimizer == 'NAG':
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True)
        elif args.optimizer == 'Adam':
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
        elif args.optimizer == 'AdamW':
            decay, no_decay = [], []
            def should_no_decay(name):
                nd_keys = [
                    ".bias", "bn", "gn", "ln", "norm",      # norms/biases
                    "beta", "tau", "v_th", "threshold",     # neuron dynamics
                    "refrac", "alpha", "t_const", "dt",     # more dynamics
                    "mem", "state", "running"               # state-like params
                ]
                lname = name.lower()
                return any(k in lname for k in nd_keys)

            if args.train_mode in ['BP','FA'] :
                for n, p in model.named_parameters():
                    if not p.requires_grad: 
                        continue
                    (no_decay if should_no_decay(n) else decay).append(p)
                optimizer = torch.optim.AdamW(
                        [
                            {"params": decay,     "weight_decay": 5e-4},   # T≈20 default; use 5e-4 for T≈60
                            {"params": no_decay,  "weight_decay": 0.0},
                        ],
                        lr=args.lr, betas=(0.9, 0.999), eps=1e-8
                    )
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        elif args.optimizer == 'RMSprop':
            optimizer = optim.RMSprop(model.parameters(), lr=args.lr)
        else:
            raise NameError("=== ERROR: optimizer " + str(args.optimizer) + " not supported")
        
        # Loss function
        if args.loss == 'MSE':
            loss = (F.mse_loss, (lambda l : l))
        elif args.loss == 'BCE':
            loss = (F.binary_cross_entropy, (lambda l : l))
        elif args.loss == 'CE':
            loss = (F.cross_entropy, (lambda l : torch.max(l, 1)[1]))
        elif args.loss == 'CESmooth':
            loss = (torch.nn.CrossEntropyLoss( label_smoothing=0.01), (lambda l : torch.max(l, 1)[1])) 
        else:
            raise NameError("=== ERROR: loss " + str(args.loss) + " not supported")
        best = -1
        print("\n\n=== Starting model training with %d epochs:\n" % (args.epochs,))        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.attack is not None:
            attack_epoch(args, model, dual, device, test_loader)
        elif args.fisher:
            fisher_epoch(args, model, device, train_loader, optimizer, loss)
        else:
            for epoch in range(1, args.epochs + 1):
                
                # Compute accuracy on training and testing set
                print("\nSummary of epoch %d:" % (epoch))
                # Training
                train_epoch(args, model, device, train_loader, optimizer, loss)
                # test_epoch(args, model, device, traintest_loader, loss, 'Train')
                acc = test_epoch(args, model, device, test_loader, loss, 'Test')
                scheduler.step()
                
                # save model
                if acc > best:
                    best = acc
                    if args.save:
                        torch.save(model.state_dict() , f"./pretrain/model_{args.dataset}_{args.topology}_{args.train_mode}_{trial}_{args.hidden_act}.pth")
            print(f'Best Performance {best} of Trial {trial}')
    return best

def train_epoch(args, model, device, train_loader, optimizer, loss):
    model.train()
    test_loss, correct = 0, 0
    if args.freeze_conv_layers:
        for i in range(model.module.conv_to_fc):
            for param in model.module.layers[i].conv.parameters():
                param.requires_grad = False
            
    for batch_idx, (data, label) in enumerate(tqdm(train_loader)):
        data, label = data.to(device), label.to(device)
        if args.regression:
            targets = label
        else:
            targets = torch.zeros(label.shape[0], args.label_features, device=device).scatter_(1, label.unsqueeze(1), 1.0)
        if args.dataset == 'DVSGesture':
            data = data.permute(1, 0, 2, 3, 4) 
        model.zero_grad()
        output = model(data, targets, args.time_steps)
        loss_val = loss[0](output, loss[1](targets))

        # --- confidence penalty: -beta * H(p) = beta * sum p log p ---
        # logp = F.log_softmax(output, dim=-1)
        # p = logp.exp()
        # conf_pen = (p * logp).sum(dim=1).mean()           # equals -H averaged
        # conf_term = 1e-3 * conf_pen                  # add to CE

        # # --- logit L2 (per-sample, averaged) ---
        # logit_l2 = 1e-4 * output.pow(2).mean()

        # optimizer.zero_grad()
        
        loss_val = loss_val # + conf_term + logit_l2
        loss_val.backward()
         
        optimizer.step()
        pred = output.max(1, keepdim=True)[1]
        
        # c1, c5 = topk_correct(logits, y, topk=(1,5))
        correct += pred.eq(label.view_as(pred)).sum().item()
    acc = 100. * correct / len(train_loader.dataset)
    print(f"\t[Training set], Accuracy: {acc}")


def fisher_epoch(args, model, device, train_loader, optimizer, loss):
    # print ('Ep',str(max(args.fisher_samples)),'--total time', str(args.time_steps))
    precision_matrices = torch.zeros((len(args.fisher_samples), args.time_steps, len(model.layers)))
    ep_idx = 0
    for ep in range(max(args.fisher_samples)):
        model.eval()
        for step, (data, targets) in enumerate(tqdm(train_loader)):
            model.zero_grad()
            data, targets = data.to(device), targets.to(device)
            targets = torch.zeros(targets.shape[0], args.label_features, device=device).scatter_(1, targets.unsqueeze(1), 1.0)
            output = model(data, targets, args.time_steps)
            if ep in args.fisher_sample:
                fisher_to_time = [output[0]]
                for time_step in range(1,args.time_steps):
                    fisher_to_time.append(output[time_step] + fisher_to_time[-1])
                    loss_val = loss[0](fisher_to_time[-1], loss[1](targets))
                    optimizer.zero_grad()
                    loss_val.backward(retain_graph=True)
                    layer_num = 0
                    for n, p in model.named_parameters():
                        if n.endswith('weight'):
                            precision_matrices[ep_idx][time_step][layer_num]+= (p.grad.data.cpu() ** 2 /len(train_loader)).sum() #100
                            layer_num += 1
            output = torch.stack(output).sum(dim=0)
            loss_val = loss[0](output, loss[1](targets))
            loss_val.backward() # now the graph is freed, and next process of batch gradient descent is ready
            optimizer.step()
        if ep in args.fisher_samples:
            ep_idx += 1
    torch.save(precision_matrices, f'precision_matrices_{args.dataset}_{args.train_mode}_{args.conv_act}.pt')

def test_epoch(args, model, device, test_loader, loss, phase):
    model.eval()

    test_loss, correct = 0, 0
    len_dataset = len(test_loader.dataset)
    
    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device), label.to(device)
            if args.dataset == 'DVSGesture':
                data = data.permute(1, 0, 2, 3, 4) 
            if args.regression:
                targets = label
            else:
                targets = torch.zeros(label.shape[0], args.label_features, device=device).scatter_(1, label.unsqueeze(1), 1.0)
            output = model(data, None, args.time_steps)
            test_loss += loss[0](output, loss[1](targets)).item()
            pred = output.max(1, keepdim=True)[1]
            if not args.regression:
                correct += pred.eq(label.view_as(pred)).sum().item()
    
    loss = test_loss / len_dataset
    if args.attack == 'backdoor':
        acc = 100. * correct / len_dataset
        if phase == 'Train':
            print("\t[Poisoned set] Loss: %6f, Accuracy: %6.2f%%" % (loss, acc))
        else:
            print("\t[Clean set] Loss: %6f, Accuracy: %6.2f%%" % (loss, acc))
    else:
        if not args.regression:
            acc = 100. * correct / len_dataset
            print("\t[%5sing set] Loss: %6f, Accuracy: %6.2f%%" % (phase, loss, acc))
        else:
            print("\t[%5sing set] Loss: %6f" % (phase, loss))
    return acc

# restores the tensors to their original scale
def denorm(batch, mean=[x/255.0 for x in [125.3, 123.0, 113.9]], std=[x/255.0 for x in [63.0, 62.1, 66.7]]):
    if isinstance(mean, list):
        mean = torch.tensor(mean).to(batch.get_device())
    if isinstance(std, list):
        std = torch.tensor(std).to(batch.get_device())
    # if len(batch.shape) == 5:
    #     ret = []
    #     for i in batch:
    #         ret.append( i * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1))
    #     return torch.stack(ret, dim=0)
    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)

def fgsm_attack(args, model, image, target, alpha=2/255, time_steps=5, norm=None):
    model.zero_grad()
    if args.dataset == 'DVSGesture':
        image = image
    else:
        image = image.expand(time_steps, -1, -1, -1, -1)
    image.requires_grad = True
    model.train()
    if isinstance(model, models.NetworkBuilderANN):
        image_ann = image.mean(dim=0)
        output = model(image_ann, target, 1)
    if isinstance(model, models.NetworkBuilderRateSNN):
        if args.dataset == 'DVSGesture':
            image_rate = image.mean(dim=1)
        else:
            image_rate = image.mean(dim=0)
        output = model(image_rate, target, image.shape[1])
    else:
        output = model(image, target, time_steps)
    loss = F.cross_entropy(output, target)
    # loss.backward(retain_graph=True, create_graph=True)
    # loss = F.mse_loss(output, target)
    loss.backward(retain_graph=True)
    
    data_grad = image.grad.data
    sign_data_grad = data_grad.sign()
    # use to clean cache
    for p in model.parameters():
        p.grad = None
    image.grad = None

    data_denorm = denorm(image.clone().detach(), norm[0], norm[1]) if norm else image.clone().detach()

    # print(f'positive sign {(sign_data_grad > 0).sum()/sign_data_grad.numel()}')
    # print(f'negative sign {(sign_data_grad < 0).sum()/sign_data_grad.numel()}')
    # print(f'zero sign {(sign_data_grad == 0).sum()/sign_data_grad.numel()}')
    perturbed_image = data_denorm + alpha * sign_data_grad
    if args.dataset != 'DVSGesture':
        perturbed_image = torch.clamp(perturbed_image, 0, 1)
    if norm:
        normalizer = transforms.Normalize(mean=norm[0], std=norm[1])
    perturbed_image = normalizer(perturbed_image) if norm else perturbed_image
    del loss
    return perturbed_image

def pgd_attack(args, model, images, target, eps=0.1, alpha=2/255, iters=40, time_steps=5, norm=False) :
   
    loss = nn.CrossEntropyLoss()
    
    images = images.expand(time_steps, -1, -1, -1, -1)
    images = denorm(images, norm[0], norm[1]) if norm else images
    images_adv = images.detach().clone()
    normalizer = transforms.Normalize(mean=norm[0], std=norm[1])
    images_adv = normalizer(images_adv) if norm else images_adv
    for i in range(iters) :    
        images_adv.requires_grad = True
        if isinstance(model, models.NetworkBuilderANN):
            image_ann = images_adv.mean(dim=0)
            outputs = model(image_ann, target, 1)
        else:
            outputs = model(images_adv, target, time_steps)

        model.zero_grad()
        cost = loss(outputs, target)
        cost.backward()

        grad = images_adv.grad.sign().detach()
        images_adv = denorm(images_adv, norm[0], norm[1]) if norm else images_adv
        images_adv = images_adv + alpha * grad
        images_adv = images + torch.clamp(images_adv - images, min=-eps, max=eps)
        images_adv = images_adv.detach()
        images_adv = torch.clamp(images_adv, min=0, max=1)
        images_adv = normalizer(images_adv) if norm else images_adv
    return images_adv
# def pgd_attack(model, images, target, eps=0.3, alpha=2/255, iters=40, time_steps=5, norm=False) :
        
#     images = images.expand(time_steps, -1, -1, -1, -1)
#     loss = nn.CrossEntropyLoss()
        
#     ori_images = images.data
    
#     normalizer = transforms.Normalize(mean=norm[0], std=norm[1])
#     for i in range(iters) :    
#         images.requires_grad = True
#         model.train()
#         if isinstance(model, models.NetworkBuilderANN):
#             image_ann = images.mean(dim=0)
#             outputs = model(image_ann, target, 1)
#         else:
#             outputs = model(images, target, time_steps)

#         model.zero_grad()
#         cost = loss(outputs, target)
#         cost.backward()

#         adv_images = images + alpha*images.grad.sign()
#         eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        
#         images = denorm(images, norm[0], norm[1]) if norm else images
#         images = torch.clamp(ori_images + eta, min=0, max=1).detach_()
#         images = normalizer(images) if norm else images
#     return images

def attack_epoch(args, model, dual, device, test_loader):
    if args.dataset == 'MNIST':
        norm = [[0.0,],[1.0,]]
    elif args.dataset == 'DVSGesture':
        norm = None  
    else:
        norm = [[x/255.0 for x in [125.3, 123.0, 113.9]], [x/255.0 for x in [63.0, 62.1, 66.7]]]
    # Loop over all examples in test set
    for alpha_iter, alpha in enumerate(args.attack_alpha):
        correct = 0
        cnt = 0
        dist_cnt = 0
        for idx, (data, target) in enumerate(tqdm(test_loader, unit="batch")):
            data, target = data.to(device), target.to(device)
            targets = torch.zeros(target.shape[0], args.label_features, device=device).scatter_(1, target.unsqueeze(1), 1.0)
            if args.dataset == 'DVSGesture':
                data = data.permute(1, 0, 2, 3, 4)
            # Call FGSM Attack
            if args.use_rate:
                perturbed_data = fgsm_attack(args, dual, data, targets, alpha/255, \
                                             args.time_steps, norm=norm)
            elif args.attack == 'fgsm':
                perturbed_data = fgsm_attack(args, model, data, targets, alpha/255, \
                                             args.time_steps, norm=norm)
            elif args.attack == 'pgd':
                perturbed_data = pgd_attack(args, model, data, targets, args.attack_eps, \
                                            alpha/255, args.attack_iter, args.time_steps, norm=norm)
            elif args.attack in ['hybpgd', 'annpgd', 'pgdbb','hybpgdbb', 'annpgdbb']:
                perturbed_data = pgd_attack(args, dual, data, targets, args.attack_eps, \
                                            alpha/255, args.attack_iter, args.time_steps, norm=norm)
                
            elif args.attack in ['hybfgsm', 'hybfgsmbb',  'annfgsm', 'fgsmbb', 'annfgsmbb']:
                perturbed_data = fgsm_attack(args, dual, data, targets, alpha/255, \
                                             args.time_steps, norm=norm)
            perturbed_data = perturbed_data.detach()
            cnt += data.shape[0]
            dist_cnt += torch.abs(perturbed_data - data).reshape(data.shape[0], -1).mean(-1).sum()
            output = model(perturbed_data, None, args.time_steps) #<<==== measure
            # Check for success
            final_pred = torch.argmax(output, axis=1)
            correct += torch.eq(final_pred, target).sum()
            model.zero_grad()
            del data, perturbed_data
        # Calculate final accuracy for this epsilon

        final_acc = correct/float(len(test_loader.dataset))
        if args.attack_iter == -1:
            print(f"Alpha: {alpha}/255 FGSM Attack Accuracy = {correct} / {len(test_loader.dataset)} = {final_acc * 100}%")
        else:
            print(f"Alpha: {alpha}/255 Epsilon: {args.attack_eps} Iter: {args.attack_iter} PGD Attack Accuracy = {correct} / {len(test_loader.dataset)} = {final_acc* 100}%")
        # print(f'perturbation_distance { dist_cnt / cnt}')

def create_conversion_model(args, device):
    dual = None
    if args.use_rate is True:
        pretrain = torch.load(args.pretrained)
        if args.attack.startswith('hyb'):
            dual = models.NetworkBuilderRateSNN(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode='BP', dropout=args.dropout, conv_act=args.conv_act, 
                                hidden_act=args.hidden_act, output_act=args.output_act, fc_zero_init=args.fc_zero_init, 
                                act_args={'beta':pretrain.get('module.layers.0.act.act.beta'), 'thr':pretrain.get('module.layers.0.act.act.threshold'), 
                                          'time_steps':args.time_steps, 'use_rate':args.use_rate},
                                loss=args.loss, use_mem=args.use_mem, fisher=False, device=device)
        else:
            dual = models.NetworkBuilderRateSNN(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode=args.train_mode, dropout=args.dropout, conv_act=args.conv_act, 
                                hidden_act=args.hidden_act, output_act=args.output_act, fc_zero_init=args.fc_zero_init, 
                                act_args={'beta':pretrain.get('module.layers.0.act.act.beta'), 'thr':pretrain.get('module.layers.0.act.act.threshold'), 
                                          'time_steps':args.time_steps, 'use_rate':args.use_rate},
                                loss=args.loss, use_mem=args.use_mem, fisher=False, device=device)
        # Load model into BP model
        
        w = []
        b = []
        rec_w = []
        rec_b = []
        fb_w = []
        for v,p in pretrain.items():
            if v.endswith('recurrent.weight'):
                rec_w.append(p)
            elif v.endswith('recurrent.bias'):
                rec_b.append(p)
            elif v.endswith('fixed_fb_weights'):
                fb_w.append(p)
            elif v.endswith('weight'):
                w.append(p)
            elif v.endswith('bias'):
                b.append(p)
            
        c_w= 0
        c_b = 0
        c_rw = 0
        c_rb = 0
        c_fb = 0
        
        for n, p in dual.named_parameters():
            if n.endswith('fixed_fb_weights'):
                p.data = fb_w[c_fb].data.clone()
                c_fb += 1
            elif n.endswith('recurrent.weight'):
                p.data = rec_w[c_rw].data.clone()
                c_rw += 1
            elif n.endswith('recurrent.bias'):
                p.data = rec_b[c_rb].data.clone()
                c_rb += 1
            elif n.endswith('weight'):
                p.data = w[c_w].data.clone()
                c_w += 1
            elif n.endswith('bias'):
                p.data = b[c_b].data.clone()
                c_b += 1
               
                    
    elif args.attack.endswith('bb'):
        dual_mode = 'BP'
        out_act = args.output_act
        if  args.attack == 'hybfgsmbb' or args.attack == 'hybpgdbb':
            # bb_model_path = 
            # out_act = 'lif'
            # pretrain = torch.load(args.pretrained) if args.attack == 'dual' else torch.load(bb_model_path)
            # dual = models.NetworkBuilder(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
            #                     label_features=args.label_features, train_batch_size=args.test_batch_size, 
            #                     train_mode=dual_mode, dropout=args.dropout, conv_act=args.conv_act, 
            #                     hidden_act=args.hidden_act, output_act=out_act, fc_zero_init=args.fc_zero_init, 
            #                     act_args={'beta':pretrain.get('layers.0.act.act.beta'), 'thr':pretrain.get('layers.0.act.act.threshold'), 
            #                               'time_steps':args.time_steps, 'use_rate':args.use_rate},
            #                     loss=args.loss, use_mem=False, fisher=False, device=device)
            print(pretrain.get('module.layers.0.act.act.beta'))
            pretrain = torch.load(f"./pretrain/model_{args.dataset}_{args.topology}_{args.train_mode}_1_{args.hidden_act}.pth")
            dual = models.NetworkBuilder(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                    label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                    train_mode='BP', dropout=args.dropout, conv_act=args.conv_act, 
                                    hidden_act=args.hidden_act, output_act=args.output_act, fc_zero_init=args.fc_zero_init, 
                                    act_args={'beta':pretrain.get('module.layers.0.act.act.beta'), 'thr':pretrain.get('module.layers.0.act.act.threshold'), 
                                              'time_steps':args.time_steps, 'use_rate':args.use_rate},
                                    loss=args.loss, use_mem=args.use_mem, fisher=False, device=device)
            # Load model into BP model
            
            w = []
            b = []
            for v,p in pretrain.items():
                print(v)
                if v.endswith('weight'):
                    w.append(p)
                elif v.endswith('bias'):
                    b.append(p)
    
            c_w = 0
            c_b = 0
            for n, p in dual.named_parameters():
                print(n)
                if n.endswith('fixed_fb_weights'):
                    continue
                elif n.endswith('weight'):
                    p.data = w[c_w].data.clone()
                    c_w += 1
                elif n.endswith('bias'):
                    p.data = b[c_b].data.clone()
                    c_b += 1
        elif args.attack == 'annfgsmbb' or args.attack == 'annpgdbb':
            bb_model_path = f"./pretrain_ann/model_{args.dataset}_{args.topology}_BP_1_tanh.pth"
            pretrain = torch.load(args.pretrained) if args.attack == 'dual' else torch.load(bb_model_path)
            dual = models.NetworkBuilderANN(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode='BP', dropout=args.dropout, conv_act='relu', fc_zero_init=args.fc_zero_init,
                                hidden_act='relu', output_act='tanh', # if args.output_act == 'none' else 'relu', 
                                act_args=None, loss=args.loss, use_mem=False, fisher=False, device=device)
            dual.load_state_dict(pretrain)
        elif args.attack == 'fgsmbb' or args.attack == 'pgdbb':
            dual_mode = args.train_mode
            bb_model_path = f"./pretrain/model_{args.dataset}_{args.topology}_{args.train_mode}_1_{args.hidden_act}.pth"
            pretrain = torch.load(args.pretrained) if args.attack == 'dual' else torch.load(bb_model_path)
            dual = models.NetworkBuilder(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode=dual_mode, dropout=args.dropout, conv_act=args.conv_act, 
                                hidden_act=args.hidden_act, output_act=out_act, fc_zero_init=args.fc_zero_init, 
                                act_args={'beta':pretrain.get('module.layers.0.act.act.beta'), 'thr':pretrain.get('module.layers.0.act.act.threshold'), 
                                          'time_steps':args.time_steps, 'use_rate':args.use_rate},
                                loss=args.loss, use_mem=False, fisher=False, device=device)
            
        
            dual.load_state_dict(pretrain)
    elif args.attack == 'hybpgd' or args.attack == 'hybfgsm':
        pretrain = torch.load(args.pretrained)
        dual = models.NetworkBuilder(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode='BP', dropout=args.dropout, conv_act=args.conv_act, 
                                hidden_act=args.hidden_act, output_act=args.output_act, fc_zero_init=args.fc_zero_init, 
                                act_args={'beta':pretrain.get('module.layers.0.act.act.beta'), 'thr':pretrain.get('module.layers.0.act.act.threshold'), 
                                          'time_steps':args.time_steps, 'use_rate':args.use_rate},
                                loss=args.loss, use_mem=args.use_mem, fisher=False, device=device)
        # Load model into BP model
        
        w = []
        b = []
        for v,p in pretrain.items():
            if v.endswith('weight'):
                w.append(p)
            elif v.endswith('bias'):
                b.append(p)

        c_w= 0
        c_b = 0
        for n, p in dual.named_parameters():
            if n.endswith('fixed_fb_weights'):
                continue
            elif n.endswith('weight'):
                p.data = w[c_w].data.clone()
                c_w += 1
            elif n.endswith('bias'):
                p.data = b[c_b].data.clone()
                c_b += 1
    elif args.attack == 'annpgd' or args.attack == 'annfgsm':
        dual = models.NetworkBuilderANN(args.topology, input_size=args.input_size, input_channels=args.input_channels, 
                                label_features=args.label_features, train_batch_size=args.test_batch_size, 
                                train_mode='BP', dropout=args.dropout, conv_act='relu', fc_zero_init=args.fc_zero_init,
                                hidden_act='relu', output_act='none', # if args.output_act == 'none' else 'relu', 
                                act_args=None, loss=args.loss, use_mem=False, fisher=False, device=device)
        # Load model into BP model
        pretrain = torch.load(args.pretrained)
        w = []
        b = []
        for v,p in pretrain.items():
            if v.endswith('fc.weight') or v.endswith('conv.weight') or v.endswith('fc.module.weight') or v.endswith('conv.module.weight'):
                w.append(p)
            elif v.endswith('fc.bias') or v.endswith('conv.bias') or v.endswith('fc.module.bias') or v.endswith('conv.module.bias'):
                b.append(p)
        c_w= 0
        c_b = 0
        for n, p in dual.named_parameters():
            if n.endswith('weight'):
                p.data = w[c_w].data.clone()
                c_w += 1
            elif n.endswith('bias'):
                p.data = b[c_b].data.clone()
                c_b += 1
    
    if dual and args.cuda:
        dual.cuda()
    return dual
