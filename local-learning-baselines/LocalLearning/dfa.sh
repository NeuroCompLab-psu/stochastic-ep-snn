outputact=none
hiddenact=lif
data=CIFAR10aug
for train_mtd in DFA
do
    for i in $(seq 1 1)
    do
        CUDA_VISIBLE_DEVICES=2 python main.py --output-act ${outputact} --time-steps 1  --test-batch-size 20 \
        --conv-act ${hiddenact} --hidden-act ${hiddenact} --dataset ${data} --train-mode ${train_mtd} --batch-size 75 \
        --topology CONV_64_3_1_1_1_CONV_128_3_1_1_1_CONV_256_3_1_1_1_CONV_256_3_1_1_1_FC_10 \
        --beta 0.7  --thr 0.9 --epochs 150 --lr 4e-4 
    done
done
