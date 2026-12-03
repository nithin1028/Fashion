#coding=utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import time
from dataset import CPDataset, CPDataLoader
from network import GMM, UnetGenerator, load_checkpoint
try:
    from tensorboardX import SummaryWriter
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        class SummaryWriter(object):
            def __init__(self, log_dir=None):
                self.log_dir = log_dir or 'tensorboard'
                if not os.path.exists(self.log_dir):
                    os.makedirs(self.log_dir)
            def add_scalar(self, *args, **kwargs):
                pass
            def add_image(self, *args, **kwargs):
                pass
            def close(self):
                pass
from visual import board_add_image, board_add_images, save_images
def get_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default = "GMM")
    parser.add_argument("--gpu_ids", default = "")
    parser.add_argument('-j', '--workers', type=int, default=1)
    parser.add_argument('-b', '--batch-size', type=int, default=4)
    parser.add_argument("--dataroot", default = "data")
    parser.add_argument("--datamode", default = "train")
    parser.add_argument("--stage", default = "GMM")
    parser.add_argument("--data_list", default = "train_pairs.txt")
    parser.add_argument("--fine_width", type=int, default = 192)
    parser.add_argument("--fine_height", type=int, default = 256)
    parser.add_argument("--radius", type=int, default = 5)
    parser.add_argument("--grid_size", type=int, default = 5)
    parser.add_argument('--tensorboard_dir', type=str, default='tensorboard', help='save tensorboard infos')
    parser.add_argument('--result_dir', type=str, default='result', help='save result infos')
    parser.add_argument('--checkpoint', type=str, default='', help='model checkpoint for test')
    parser.add_argument("--display_count", type=int, default = 1)
    parser.add_argument("--shuffle", action='store_true', help='shuffle input data')
    opt = parser.parse_args()
    return opt
def get_device(opt):
    if opt.gpu_ids != '' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def test_gmm(opt, test_loader, model, board, device):
    model.to(device)
    model.eval()
    base_name = os.path.basename(opt.checkpoint)
    save_dir = os.path.join(opt.result_dir, base_name, opt.datamode)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    warp_cloth_dir = os.path.join(save_dir, 'warp-cloth')
    if not os.path.exists(warp_cloth_dir):
        os.makedirs(warp_cloth_dir)
    warp_mask_dir = os.path.join(save_dir, 'warp-mask')
    if not os.path.exists(warp_mask_dir):
        os.makedirs(warp_mask_dir)
    for step, inputs in enumerate(test_loader.data_loader):
        iter_start_time = time.time()
        c_names = inputs['c_name']
        im = inputs['image'].to(device)
        im_pose = inputs['pose_image'].to(device)
        im_h = inputs['head'].to(device)
        shape = inputs['shape'].to(device)
        agnostic = inputs['agnostic'].to(device)
        c = inputs['cloth'].to(device)
        cm = inputs['cloth_mask'].to(device)
        im_c =  inputs['parse_cloth'].to(device)
        im_g = inputs['grid_image'].to(device)  
        in_b = model.extractionB.model[0].in_channels
        grid, theta = model(agnostic, cm if in_b == 1 else c)
        warped_cloth = F.grid_sample(c, grid, padding_mode='border', align_corners=False)
        warped_mask = F.grid_sample(cm, grid, padding_mode='zeros', align_corners=False)
        warped_grid = F.grid_sample(im_g, grid, padding_mode='zeros', align_corners=False)
        visuals = [ [im_h, shape, im_pose], 
                   [c, warped_cloth, im_c], 
                   [warped_grid, (warped_cloth+im)*0.5, im]]
        save_images(warped_cloth, c_names, warp_cloth_dir) 
        save_images(warped_mask*2-1, c_names, warp_mask_dir) 
        if (step+1) % opt.display_count == 0:
            board_add_images(board, 'combine', visuals, step+1)
            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f' % (step+1, t), flush=True)
def test_tom(opt, test_loader, model, board, device):
    model.to(device)
    model.eval()
    
    base_name = os.path.basename(opt.checkpoint)
    save_dir = os.path.join(opt.result_dir, base_name, opt.datamode)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    try_on_dir = os.path.join(save_dir, 'try-on')
    if not os.path.exists(try_on_dir):
        os.makedirs(try_on_dir)
    print('Dataset size: %05d!' % (len(test_loader.dataset)), flush=True)
    for step, inputs in enumerate(test_loader.data_loader):
        iter_start_time = time.time()
        
        im_names = inputs['im_name']
        im = inputs['image'].to(device)
        im_pose = inputs['pose_image']
        im_h = inputs['head']
        shape = inputs['shape']

        agnostic = inputs['agnostic'].to(device)
        c = inputs['cloth'].to(device)
        cm = inputs['cloth_mask'].to(device)

        in_channels = model.model.model[0].in_channels
        if in_channels == 26:
            outputs = model(torch.cat([agnostic, c, cm], 1))
        else:
            outputs = model(torch.cat([agnostic, c], 1))
        p_rendered, m_composite = torch.split(outputs, 3,1)
        p_rendered = torch.tanh(p_rendered)
        m_composite = torch.sigmoid(m_composite)
        p_tryon = c * m_composite + p_rendered * (1 - m_composite)

        visuals = [ [im_h, shape, im_pose], 
                   [c, 2*cm-1, m_composite], 
                   [p_rendered, p_tryon, im]]
            
        save_images(p_tryon, im_names, try_on_dir) 
        if (step+1) % opt.display_count == 0:
            board_add_images(board, 'combine', visuals, step+1)
            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f' % (step+1, t), flush=True)
def get_gmm_config(checkpoint_path):
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        w_b = state_dict.get('extractionB.model.0.weight')
        extract_b_nc = w_b.shape[1] if (w_b is not None and w_b.dim() == 4) else 3
        last_norm = 'extractionA.model.17.weight' in state_dict
        strict = 'gridGen.grid_X' in state_dict
        return extract_b_nc, last_norm, strict
    return 3, True, True
def get_tom_input_nc(checkpoint_path):
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        first_weight = state_dict.get('model.model.0.weight')
        if first_weight is not None and first_weight.dim() == 4:
            return first_weight.shape[1]
    return 25
def main():
    opt = get_opt()
    print(opt)
    print("Start to test stage: %s, named: %s!" % (opt.stage, opt.name)) 
    device = get_device(opt)
    train_dataset = CPDataset(opt)
    train_loader = CPDataLoader(opt, train_dataset)
    if not os.path.exists(opt.tensorboard_dir):
        os.makedirs(opt.tensorboard_dir)
    board = SummaryWriter(log_dir = os.path.join(opt.tensorboard_dir, opt.name))
    if opt.stage == 'GMM':
        extract_b_nc, last_norm, strict = get_gmm_config(opt.checkpoint)
        model = GMM(opt, extract_b_nc=extract_b_nc, last_norm=last_norm)
        load_checkpoint(model, opt.checkpoint, strict=strict)
        with torch.no_grad():
            test_gmm(opt, train_loader, model, board, device)
    elif opt.stage == 'TOM':
        input_nc = get_tom_input_nc(opt.checkpoint)
        model = UnetGenerator(input_nc, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)
        load_checkpoint(model, opt.checkpoint)
        with torch.no_grad():
            test_tom(opt, train_loader, model, board, device)
    else:
        raise NotImplementedError('Model [%s] is not implemented' % opt.stage)
  
    print('Finished test %s, named: %s!' % (opt.stage, opt.name))

if __name__ == "__main__":
    main()