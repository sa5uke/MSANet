import argparse
from dataset import Dataset
from torchvision import transforms
import transform
from torch.utils import data
import torch
from collections import OrderedDict
from model.MSANet import Model
import os
import numpy as np
import IOU
import datetime
import torch.distributed as dist
import random
from Smeasure import S_object,S_region
from tqdm import tqdm
from thop import profile


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
p = OrderedDict()
p['lr_bone'] = 1e-4 # Learning rate
p['lr_branch'] = 1e-3
p['wd'] = 0.0005  # Weight decay
p['momentum'] = 0.90  # Momentum
# weigth_decay_epoch = [29, 59]
showEvery = 40

CE = torch.nn.BCELoss(reduction='mean')
IOU = IOU.IOU(size_average=True)

def structure_loss(pred, mask):
    bce = CE(torch.sigmoid(pred), mask)
    iou = IOU(torch.sigmoid(pred), mask)
    return bce + iou


def p_structure_loss(pred, mask):
    bce = CE(pred, mask)
    iou = IOU(pred, mask)
    return bce + iou

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

parser = argparse.ArgumentParser()
print(torch.cuda.is_available())

parser.add_argument('--cuda', type=bool, default=True)  # 是否使用cuda

# train
parser.add_argument('--epoch', type=int, default=100)
parser.add_argument('--epoch_save', type=int, default=5)
parser.add_argument('--save_fold', type=str, default='./checkpoints')  # 训练过程中输出的保存路径
parser.add_argument('--input_size', type=int, default=320)
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--num_thread', type=int, default=16)
parser.add_argument('--spatial_ckpt', type=str, default='checkpoints\pretrain\spatial\spatial_bone.pth')
parser.add_argument('--flow_ckpt', type=str, default='checkpoints\pretrain\\flow\\flow_bone.pth')
parser.add_argument('--depth_ckpt', type=str, default='checkpoints\pretrain\depth\depth_bone.pth')
parser.add_argument('--model_path', type=str, default='')
parser.add_argument('--local_rank', default=-1, type=int, help='node rank for distributed training')

# Misc
parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])
config = parser.parse_args()

config.save_fold = config.save_fold + '/' + '125'
if not os.path.exists("%s" % (config.save_fold)):
    os.mkdir("%s" % (config.save_fold))

def test(test_loader,model,epoch,save_path):
    global best_sm,best_epoch
    model.eval()
    s_sum = 0
    with torch.no_grad():
        for i, data_batch in enumerate(tqdm(test_loader)):
            image,label, flow, depth, name, split, size = data_batch['image'],data_batch['label'], data_batch['flow'], data_batch['depth'], \
                                            data_batch['name'], data_batch['split'], data_batch['size']

            image,flow,depth, label = image.cuda(),flow.cuda(),depth.cuda(), label.cuda()
            decoder_out, rfd_out_enh, rfd_out = model(
                image, flow, depth)
            pre1 = torch.nn.Sigmoid()(decoder_out[0]).squeeze(0)
            pre1 = (pre1 - torch.min(pre1)) / (torch.max(pre1) - torch.min(pre1))
            gt = label[0]
            gt[gt >= 0.5] = 1
            gt[gt < 0.5] = 0
            alpha = 0.5
            y = gt.mean()
            if y == 0:
                x = pre1.mean()
                Q = 1.0 - x
            elif y == 1:
                x = pre1.mean()
                Q = x
            else:
                Q = alpha * S_object(pre1, gt) + (1 - alpha) * S_region(pre1, gt)
                if Q.item() < 0:
                    Q = torch.FloatTensor([0.0])
            s_sum += Q.item()
        sm = s_sum / len(test_loader.dataset)

        if epoch==0:
            best_sm=sm
            best_epoch=epoch+1
            torch.save(model.state_dict(), '%s/epoch_%d_best.pth' % (save_path,epoch+16))
        else:
            if sm>=best_sm:
                best_sm=sm
                best_epoch=epoch+1
                torch.save(model.state_dict(), '%s/epoch_%d_best.pth' % (save_path,epoch+16))
        print('Epoch: {} sm: {} ####  best_sm: {} bestEpoch: {}'.format(epoch+1,sm,best_sm,best_epoch))
        return sm


if __name__ == '__main__':
    set_seed(1024)

    composed_transforms_ts = transforms.Compose([
        transform.RandomFlip(),
        #transform.RandomRotate(),
        transform.colorEnhance(),
        transform.randomPeper(),
        transform.FixedResize(size=(config.input_size, config.input_size)),
        transform.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        transform.ToTensor()])
    
    dataset_train = Dataset(datasets=['RDVS'],
                            transform=composed_transforms_ts, mode='train')

    dataloader = data.DataLoader(dataset_train, batch_size=config.batch_size, num_workers=config.num_thread,
                                 drop_last=True,
                                 shuffle=True)
    print("Training Set, DataSet Size:{}, DataLoader Size:{}".format(len(dataset_train), len(dataloader)))

    composed_transforms_te = transforms.Compose([
        transform.FixedResize(size=(config.input_size, config.input_size)),
        transform.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        transform.ToTensor()])

    dataset = Dataset(datasets='RDVS', transform=composed_transforms_te, mode='test')
    test_loader = data.DataLoader(dataset, batch_size=1, num_workers=config.num_thread,
                              drop_last=True, shuffle=False)
    print("Testing Set, DataSet Size:{}, DataLoader Size:{}".format(len(dataset), len(test_loader)))

    net_bone = Model(3, mode=config.mode, spatial_ckpt=config.spatial_ckpt,
                     flow_ckpt=config.flow_ckpt, depth_ckpt=config.depth_ckpt)
    # net_bone.load_pretrain_model('checkpoints\9.1rfm++RDVS_alldata\epoch_20_best.pth')
    # print("loading best checkpoint")

    if config.cuda:
        net_bone = net_bone.cuda()

    # 创建一个随机输入
    input1, input2, input3 = torch.randn(1, 3, 320, 320), torch.randn(1, 3, 320, 320), torch.randn(1, 3, 320, 320)
    input1, input2, input3 = input1.cuda(), input2.cuda(), input3.cuda()
    # 计算 FLOPs 和参数量
    flops, params = profile(net_bone, inputs=(input1, input2, input3))
    print(f"FLOPs: {flops}, Params: {params}")




    base, head = [], []
    for name, param in net_bone.named_parameters():
        if 'rgb_bkbone' in name or 'flow_bkbone' in name or 'depth_bkbone' in name:
            base.append(param)
        else:
            head.append(param)
    optimizer_bone = torch.optim.SGD([{'params': base}, {'params': head}], lr=p['lr_bone'], momentum=p['momentum'],
                                     weight_decay=p['wd'], nesterov=True)

    optimizer_bone.zero_grad()

    # 一个epoch中训练iter_num个batch
    iter_num = len(dataloader)
    for epoch in range(config.epoch):
        loss_all = 0
        loss1_all = 0
        aveGrad = 0
        optimizer_bone.param_groups[0]['lr'] = p['lr_bone']
        optimizer_bone.param_groups[1]['lr'] = p['lr_branch']
        net_bone.zero_grad()

        net_bone.train()

        for i, data_batch in enumerate(dataloader):
            image, label, flow, depth = data_batch['image'], data_batch['label'], data_batch['flow'], data_batch[
                'depth']
            if image.size()[2:] != label.size()[2:]:
                print("Skip this batch")
                continue
            if config.cuda:
                image, label, flow, depth = image.cuda(), label.cuda(), flow.cuda(), depth.cuda()
            decoder_out, rfd_out_enh, rfd_out = net_bone(
                image, flow, depth)

            loss1 = structure_loss(decoder_out[0], label)
            loss2 = structure_loss(decoder_out[1], label)
            loss3 = structure_loss(decoder_out[2], label)
            loss4 = structure_loss(decoder_out[3], label)
            loss5 = structure_loss(decoder_out[4], label)

            loss_1 = structure_loss(rfd_out[0], label)
            loss_2 = structure_loss(rfd_out[1], label)
            loss_3 = structure_loss(rfd_out[2], label)
            loss_4 = structure_loss(rfd_out[3], label)
            loss_5 = structure_loss(rfd_out[4], label)

            loss_1_enh = structure_loss(rfd_out_enh[0], label)
            loss_2_enh = structure_loss(rfd_out_enh[1], label)
            loss_3_enh = structure_loss(rfd_out_enh[2], label)
            loss_4_enh = structure_loss(rfd_out_enh[3], label)
            loss_5_enh = structure_loss(rfd_out_enh[4], label)
            
            loss_s1 = loss1 + loss2 / 2 + loss3 / 4+ loss4 / 8+ loss5 / 16
            loss_s2 = loss_1_enh + loss_2_enh / 2 + loss_3_enh / 4+ loss_4_enh / 8+ loss_5_enh / 16
            loss_s3 = loss_1 + loss_2 / 2 + loss_3 / 4+ loss_4 / 8+ loss_5 / 16


            loss = loss_s1 + loss_s2 + loss_s3

            loss.backward()
            optimizer_bone.step()  # 更新参数
            optimizer_bone.zero_grad()  # 清除累积的梯度
            loss_all += loss.data
            loss1_all += loss1.data
            if i % showEvery == 0:
                print(
                    '%s || epoch: [%2d/%2d], iter: [%5d/%5d]  Loss ||  loss1 : %10.4f  || loss1_all : %10.4f  || sum : %10.4f' % (
                        datetime.datetime.now(), epoch+1, config.epoch, i+1, iter_num,
                        loss1.data, loss1_all/(i + 1), loss_all / (i + 1)))
                print('Learning rate: ' + str(optimizer_bone.param_groups[0]['lr']))
            
            if i == iter_num - 1:
                print(
                    '%s || epoch: [%2d/%2d], iter: [%5d/%5d]  Loss ||  loss1 : %10.4f ||  loss1_all : %10.4f  || sum : %10.4f' % (
                        datetime.datetime.now(), epoch+1, config.epoch, i+1, iter_num,
                        loss1.data,loss1_all/(i + 1),loss_all / (i + 1)))
                print('Learning rate: ' + str(optimizer_bone.param_groups[0]['lr']))

        # if  epoch % 5 == 0:
        #     torch.save(net_bone.state_dict(),
        #                '%s/epoch_%d_bone_decay.pth' % (config.save_fold, epoch))
        
        test(test_loader, net_bone, epoch, config.save_fold)
        # if epoch in weigth_decay_epoch:
        #     p['lr_bone'] *= 0.2
        #     p['lr_branch'] *= 0.2

