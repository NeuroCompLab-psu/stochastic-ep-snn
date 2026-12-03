python cifar.py --dataset 'cifar10' --workers 4 --time_step 20 --vth 0.7  --leaky 0.95  \
    --epochs 100  --start-epoch 0  --train-batch 256  --test-batch 200  --lr 0.05  \
    --warmup 400  --drop 0.05  --schedule 50 75 --gamma 0.1  \
    --momentum 0.9  --weight-decay 0.0005  --optimizer 'SGD' \
    --checkpoint 'checkpoint' --gpu-id 6 | tee id_best2
python cifar.py --dataset 'cifar10' --workers 4 --time_step 20 --vth 0.7  --leaky 0.95  \
    --epochs 100  --start-epoch 0  --train-batch 256  --test-batch 200  --lr 0.05  \
    --warmup 400  --drop 0.05  --schedule 50 75 --gamma 0.1  \
    --momentum 0.9  --weight-decay 0.0005  --optimizer 'SGD' \
    --checkpoint 'checkpoint' --gpu-id 6 | tee id_best3
python cifar.py --dataset 'cifar10' --workers 4 --time_step 20 --vth 0.7  --leaky 0.95  \
    --epochs 100  --start-epoch 0  --train-batch 256  --test-batch 200  --lr 0.05  \
    --warmup 400  --drop 0.05  --schedule 50 75 --gamma 0.1  \
    --momentum 0.9  --weight-decay 0.0005  --optimizer 'SGD' \
    --checkpoint 'checkpoint' --gpu-id 6 | tee id_best4
python cifar.py --dataset 'cifar10' --workers 4 --time_step 20 --vth 0.7  --leaky 0.95  \
    --epochs 100  --start-epoch 0  --train-batch 256  --test-batch 200  --lr 0.05  \
    --warmup 400  --drop 0.05  --schedule 50 75 --gamma 0.1  \
    --momentum 0.9  --weight-decay 0.0005  --optimizer 'SGD' \
    --checkpoint 'checkpoint' --gpu-id 6 | tee id_best5
