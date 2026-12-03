from main import *

print("=============Search Best Beta Value===========")
best = 0.8805
best_beta = 0.2
# for beta in [0.4, 0.6, 0.8]:
#     quantizer = 'sigma_delta'
#     eps_init = 0.9
#     eps_exp = 0.2
#     lambda_init = 0.6
#     lambda_exp = 0.1
#     epsilons = f'{eps_init}/t**{eps_exp}'
#     lambdas = f'{lambda_init}/t**{lambda_exp}'
#     test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
#                     lambdas = lambdas,
#                     quantizer = quantizer,
#                     hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
#                     n_epochs = 11,
#                     minibatch_size = 125, # 150
#                     n_negative_steps = 250, #150, #250,
#                     n_positive_steps = 50, #30,
#                     initial_weight_scale = 1.,
#                     beta = beta,
#                     learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
#                     skip_zero_epoch_test = True,
#                     random_flip_beta = False ,
#                     renew_activations = False,
#                     splitstream = False,
#                 )
#     if test_acc > best:
#         best = test_acc
#         best_beta = beta

best_eps = 1.
best_eps_exp = 0.2
best_lambda_init = 0.6

# print("=============Search Best eps_init Value===========")
# best = -1
# best_eps = None
# for eps_init in [0.7, 0.9, 1.]:
#     quantizer = 'sigma_delta'
#     eps_init = eps_init #0.3
#     eps_exp = 0.2
#     lambda_init = 0.6
#     lambda_exp = 0.1
#     epsilons = f'{eps_init}/t**{eps_exp}'
#     lambdas = f'{lambda_init}/t**{lambda_exp}'
#     test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
#                     lambdas = lambdas,
#                     quantizer = quantizer,
#                     hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
#                     n_epochs = 11,
#                     minibatch_size = 125, # 150
#                     n_negative_steps = 250, #150, #250,
#                     n_positive_steps = 50, #30,
#                     initial_weight_scale = 1.,
#                     beta = best_beta,
#                     learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
#                     skip_zero_epoch_test = True,
#                     random_flip_beta = False ,
#                     renew_activations = False,
#                     splitstream = False,
#                 )
#     if test_acc > best:
#         best = test_acc
#         best_eps = eps_init


# print("=============Search Best eps_exp Value===========")
# best = -1
# best_eps_exp = None
# for eps_exp in [0.1, 0.2, 0.3]:
#     quantizer = 'sigma_delta'
#     eps_init = best_eps
#     eps_exp = eps_exp
#     lambda_init = 0.6
#     lambda_exp = 0.1
#     epsilons = f'{eps_init}/t**{eps_exp}'
#     lambdas = f'{lambda_init}/t**{lambda_exp}'
#     test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
#                     lambdas = lambdas,
#                     quantizer = quantizer,
#                     hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
#                     n_epochs = 11,
#                     minibatch_size = 125, # 150
#                     n_negative_steps = 250, #150, #250,
#                     n_positive_steps = 50, #30,
#                     initial_weight_scale = 1.,
#                     beta = best_beta,
#                     learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
#                     skip_zero_epoch_test = True,
#                     random_flip_beta = False ,
#                     renew_activations = False,
#                     splitstream = False,
#                 )
#     if test_acc > best:
#         best = test_acc
#         best_eps_exp = eps_exp
# print("=============Search Best lambda_init Value===========")
# best = -1
# best_lambda_init = None
# for lambda_init in [0.4, 0.6, 0.8]:
#     quantizer = 'sigma_delta'
#     eps_init = best_eps
#     eps_exp = best_eps_exp
#     lambda_init = lambda_init
#     lambda_exp = 0.1
#     epsilons = f'{eps_init}/t**{eps_exp}'
#     lambdas = f'{lambda_init}/t**{lambda_exp}'
#     test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
#                     lambdas = lambdas,
#                     quantizer = quantizer,
#                     hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
#                     n_epochs = 11,
#                     minibatch_size = 125, # 150
#                     n_negative_steps = 250, #150, #250,
#                     n_positive_steps = 50, #30,
#                     initial_weight_scale = 1.,
#                     beta = best_beta,
#                     learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
#                     skip_zero_epoch_test = True,
#                     random_flip_beta = False ,
#                     renew_activations = False,
#                     splitstream = False,
#                 )
#     if test_acc > best:
#         best = test_acc
#         best_lambda_init = lambda_init


print("=============Search Best neg_step Value===========")
best = -1
best_neg_step = None
for neg_step in [150, 250, 350]:
    quantizer = 'sigma_delta'
    eps_init = best_eps
    eps_exp = best_eps_exp
    lambda_init = best_lambda_init
    lambda_exp = 0.1
    epsilons = f'{eps_init}/t**{eps_exp}'
    lambdas = f'{lambda_init}/t**{lambda_exp}'
    test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
                    lambdas = lambdas,
                    quantizer = quantizer,
                    hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
                    n_epochs = 11,
                    minibatch_size = 125, # 150
                    n_negative_steps = neg_step, #200
                    n_positive_steps = 50, #30,
                    initial_weight_scale = 1.,
                    beta = best_beta,
                    learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
                    skip_zero_epoch_test = True,
                    random_flip_beta = False ,
                    renew_activations = False,
                    splitstream = False,
                )
    if test_acc > best:
        best = test_acc
        best_neg_step = neg_step

best = -1
best_pos_step = None
for pos_step in [30, 50, 70]:
    quantizer = 'sigma_delta'
    eps_init = best_eps
    eps_exp = best_eps_exp
    lambda_init = best_lambda_init
    lambda_exp = 0.1
    epsilons = f'{eps_init}/t**{eps_exp}'
    lambdas = f'{lambda_init}/t**{lambda_exp}'
    test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
                    lambdas = lambdas,
                    quantizer = quantizer,
                    hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
                    n_epochs = 11,
                    minibatch_size = 125, # 150
                    n_negative_steps = best_neg_step, #200
                    n_positive_steps = pos_step, #30,
                    initial_weight_scale = 1.,
                    beta = best_beta,
                    learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
                    skip_zero_epoch_test = True,
                    random_flip_beta = False ,
                    renew_activations = False,
                    splitstream = False,
                )
    if test_acc > best:
        best = test_acc
        best_pos_step = pos_step


best = -1
best_bs = None
for bs in [100, 125, 150]:
    quantizer = 'sigma_delta'
    eps_init = best_eps
    eps_exp = best_eps_exp
    lambda_init = best_lambda_init
    lambda_exp = 0.1
    epsilons = f'{eps_init}/t**{eps_exp}'
    lambdas = f'{lambda_init}/t**{lambda_exp}'
    test_acc = experiment_cifar10_eqprop_torch(epsilons = epsilons,
                    lambdas = lambdas,
                    quantizer = quantizer,
                    hidden_sizes = [[1,28,28], [512], [256], [128], [64]],
                    n_epochs = 11,
                    minibatch_size = bs, # 150
                    n_negative_steps = best_neg_step, #200
                    n_positive_steps = best_pos_step, #30,
                    initial_weight_scale = 1.,
                    beta = best_beta,
                    learning_rate = (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 1).tolist(), # (np.array([0.25, 0.15, 0.1, 0.08, 0.05]) / 15).tolist(),
                    skip_zero_epoch_test = True,
                    random_flip_beta = False ,
                    renew_activations = False,
                    splitstream = False,
                )
    if test_acc > best:
        best = test_acc
        best_bs = bs
print(best_bs)