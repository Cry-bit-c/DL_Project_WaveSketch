# 该部分工作对应Report中"基于前馈网络的实时风格迁移: Johnson方法"部分的内容

## Experiment_1_and_2 codes
1. experiment_1_and_2: Johnson 方法的复现，调参实验，对应报告中该部分工作的实验一：损失函数调参和实验二: 多风格网络训练部分的内容\\

### Training:
python neural_style/neural_style.py train \
--dataset /root/autodl-tmp/coco2017/train2017 \
--style-image /root/autodl-tmp/project/img_ref/2.png \
--save-model-dir cry_models --epochs 2 --accel \
--content-weight 1e5 --style-weight 1e10

### Inference:
python neural_style/neural_style.py eval \
--content-image /root/autodl-tmp/project/fast_neural_style_log/img/ACEM.png \
--model {your model path} \
--output-image /root/autodl-tmp/project/fast_neural_style_log/cry_images/ACEM_style.png \
--accel

## Expriment_3 codes
1. 对应报告中该部分工作实验三:小波变换跳跃高频连接部分的内容,利用小波变换提取e1、e2层的LH、HL、HH高频子带信息，跳跃连接，尽可能减少低频语义信息的泄露。\\

2. 同时该部分代码还实现了CBAM注意力模块和对Residual Blocks的改进版本，采用ConvNext Blocks模块对网络结构进行调整，后续可持续进行相关的消融实验\\

3. 该部分代码补充实现了pytorch官方复现去除的 tv_loss 部分代码，正如报告中所示，由于采用了InstanceNorm 替代 BatchNorm和插值+卷积操作替代微步幅卷积，有效地缓解了Johnson原论文方法中易出现的"棋盘状伪影"现象(且Johnson原论文中的tv_loss也只是作为辅助正则项出现)，故本实验并未开启 tv_loss(权重设置为0),但预先实现了该损失, 该代码开源后 方便后续的实验人员进行相关的调参和消融实验\\

综上，本实验中Experiment_3部分的代码主要是为了进行小波高频跳跃连接的模型结构调整探索实验，额外实现了CBAM注意力、ConvNext Blocks、tv_loss等模块，方便使用该代码的实验人员 能够直接调用这些模块接口。

### Training:
python run_all.py \
--dataset /root/autodl-tmp/coco2017/train2017 \
--style-image /root/autodl-tmp/project/img_ref/ref.jpg \
--content-dir /root/autodl-tmp/project/fast_neural_style_all/neural_style/img \
--epochs 2 --accel
\\
该部分代码主要进行消融实验，run_all.py一次性执行多组实验，每组实验结束后，会调用训练好的模型，对预设文件夹下的内容图片进行风格迁移推理应用