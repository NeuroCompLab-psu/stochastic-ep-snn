outputact=none
hiddenact=lif
data=CIFAR10aug
for train_mtd in FA
do
    for i in $(seq 1 1)
    do
        # echo $data Method $train_mtd Model ${i} Att $alpha
        CUDA_VISIBLE_DEVICES=6 python main.py --output-act ${outputact} --time-steps 7 --test-batch-size 128 \
        --conv-act ${hiddenact} --hidden-act ${hiddenact} --dataset ${data} --train-mode ${train_mtd} --batch-size 64 \
        --topology CONV_64_3_1_1_1_CONV_128_3_1_1_1_CONV_256_3_1_1_1_CONV_256_3_1_1_1_FC_10 \
        --beta 0.7  --thr 0.9 --epochs 100 --trials 5
    done
done
